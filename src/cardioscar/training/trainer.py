# src/cardioscar/training/trainer.py

"""
Training Logic for Scar Reconstruction

Stateless training loop with early stopping and cyclical learning rate.
Orchestrators provide data and configuration, this module handles the training.
"""

import logging
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cardioscar.engines import BayesianNN, compute_group_reconstruction_loss
from cardioscar.engines.loss import precompute_group_terms
from cardioscar.utilities.batching import ScarReconstructionDataset
from cardioscar.training.config import TrainingConfig

logger = logging.getLogger(__name__)


class CyclicalLR:
    """
    Cyclical learning rate scheduler.
    
    Implements triangular cyclical learning rate as described in:
    Smith, L. N. (2017). "Cyclical Learning Rates for Training Neural Networks"
    """
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        base_lr: float = 1e-3,
        max_lr: float = 1e-2,
        step_size: int = 2000
    ):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.step_count = 0
    
    def step(self) -> None:
        """Update learning rate."""
        cycle = np.floor(1 + self.step_count / (2 * self.step_size))
        x = np.abs(self.step_count / self.step_size - 2 * cycle + 1)
        lr = self.base_lr + (self.max_lr - self.base_lr) * max(0, (1 - x))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.step_count += 1
    
    def get_last_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']


def _capture_step_graphs(model, batch_data, forward_backward):
    """
    Record the forward + loss + backward pass of each batch as a CUDA graph.

    A training step launches a few hundred small GPU kernels; on this small
    network the time goes on launching them, not on computing. Replaying a
    recorded graph runs the same kernels on the same (fixed) batch tensors
    with one launch, so the results stay bitwise identical (checked on
    patient data, --deterministic): the dropout random numbers continue the
    same sequence (the RNG state is restored after recording) and Adam runs
    outside the graph as before. The weights are not changed while
    recording (no optimizer step), and the gradients are written into fixed
    tensors that are handed to Adam after each replay.

    Returns a list of (graph, loss, grads) per batch, or None if recording
    fails (training then runs the plain loop). CARDIOSCAR_CUDA_GRAPHS=0
    turns graphs off.
    """
    params = list(model.parameters())
    rng_state = torch.cuda.get_rng_state()
    try:
        # warm-up on a side stream (required before recording)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                for batch in batch_data:
                    for p in params:
                        p.grad = None
                    forward_backward(*batch)
        torch.cuda.current_stream().wait_stream(side)

        graphs, pool = [], None
        for batch in batch_data:
            for p in params:
                p.grad = None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                loss = forward_backward(*batch)
            pool = graph.pool()
            graphs.append((graph, loss, [p.grad for p in params]))
        torch.cuda.synchronize()
    except Exception as exc:     # any failure: plain loop, same results
        logger.warning(f"CUDA graphs not used ({exc}); plain training loop")
        graphs = None
    finally:
        for p in params:
            p.grad = None
        torch.cuda.set_rng_state(rng_state)
    if graphs is not None:
        logger.info(f"  CUDA graphs: {len(graphs)} recorded (one per batch)")
    return graphs


def train_model(
    model: BayesianNN,
    dataset: ScarReconstructionDataset,
    batches: List[Tuple[int, int]],
    config: TrainingConfig,
    device: torch.device
) -> Dict:
    """
    Train scar reconstruction model with early stopping.

    On return the model holds the weights of the best epoch (lowest loss), not
    of the last one: training can diverge to a constant field after the best
    epoch, and early stopping then ends on the diverged weights.
    
    Args:
        model: BayesianNN instance
        dataset: Training dataset
        batches: List of (start, end) batch boundaries
        config: Training configuration
        device: torch.device (cpu or cuda)
    
    Returns:
        Dictionary with training history:
        - 'losses': List of epoch losses
        - 'lrs': List of learning rates
        - 'best_loss': Best loss achieved
        - 'best_epoch': Epoch where best loss occurred
        - 'converged_epoch': Epoch where training stopped
        - 'training_time': Total training time (seconds)
    
    Example:
        >>> model = BayesianNN()
        >>> dataset = ScarReconstructionDataset(coords, intensities, groups, sizes)
        >>> batches = create_complete_group_batches(dataset)
        >>> config = TrainingConfig()
        >>> history = train_model(model, dataset, batches, config, torch.device('cpu'))
        >>> history['best_loss']
        0.040348
    """
    optimizer = optim.Adam(model.parameters(), lr=config.base_lr)
    scheduler = CyclicalLR(
        optimizer,
        base_lr=config.base_lr,
        max_lr=config.max_lr,
        step_size=config.lr_step_size
    )
    
    best_loss = float('inf')
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = {'losses': [], 'lrs': []}
    
    start_time = time.time()
    
    logger.info("Starting training...")
    logger.info(f"  Max epochs: {config.max_epochs}")
    logger.info(f"  Early stopping patience: {config.early_stopping_patience}")
    logger.info(f"  Batches per epoch: {len(batches)}")
    
    # The batches are the same every epoch: copy the data to the device once,
    # and compute the loss terms that depend only on the batch once. Same
    # values and operations as before (bitwise identical results), without
    # three copies, a torch.unique and two GPU syncs per step.
    all_coords = dataset.coordinates.to(device)
    all_targets = dataset.intensities.to(device)
    all_groups = dataset.group_ids.to(device)
    batch_data = []
    for batch_start, batch_end in batches:
        coords = all_coords[batch_start:batch_end]
        targets = all_targets[batch_start:batch_end]
        groups = all_groups[batch_start:batch_end]
        batch_data.append((coords, targets, groups,
                           precompute_group_terms(targets, groups)))

    def forward_backward(coords, targets, groups, terms):
        # MC Dropout: average predictions over multiple forward passes
        mc_predictions = []
        for _ in range(config.mc_samples):
            preds = model(coords)
            mc_predictions.append(preds)
        
        # Use mean prediction for loss
        predictions = torch.stack(mc_predictions).mean(dim=0)
        
        # Compute group-based loss
        loss = compute_group_reconstruction_loss(
            predictions,
            targets,
            groups,
            precomputed=terms,
        )
        loss.backward()
        return loss

    model.train()
    graphs = None
    if device.type == 'cuda' and os.environ.get('CARDIOSCAR_CUDA_GRAPHS', '1') != '0':
        graphs = _capture_step_graphs(model, batch_data, forward_backward)
    params = list(model.parameters())

    for epoch in range(config.max_epochs):
        model.train()
        epoch_losses = []
        
        if graphs is not None:
            # replay the recorded forward + backward of each batch; Adam and
            # the learning rate step run as usual
            for graph, loss, grads in graphs:
                graph.replay()
                for p, g in zip(params, grads):
                    p.grad = g
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.detach().clone())
        else:
            # Iterate over complete-group batches
            for coords, targets, groups, terms in batch_data:
                optimizer.zero_grad()
                loss = forward_backward(coords, targets, groups, terms)
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.detach())
        
        # Epoch summary (one GPU sync per epoch; the same float values as
        # loss.item() per step)
        epoch_losses = torch.stack(epoch_losses).cpu().tolist()
        avg_loss = np.mean(epoch_losses)
        current_lr = scheduler.get_last_lr()
        
        history['losses'].append(avg_loss)
        history['lrs'].append(current_lr)
        
        # Logging
        if (epoch + 1) % 100 == 0:
            elapsed = time.time() - start_time
            logger.info(
                f"Epoch {epoch+1:5d}/{config.max_epochs} | "
                f"Loss: {avg_loss:.6f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {elapsed/60:.1f}m"
            )
        
        # Early stopping check
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config.early_stopping_patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            logger.info(f"Best loss: {best_loss:.6f} at epoch {best_epoch+1}")
            break
    
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"Restored the weights of epoch {best_epoch+1} (loss {best_loss:.6f})")

    total_time = time.time() - start_time
    logger.info(f"Training completed in {total_time/60:.1f} minutes")
    
    return {
        'losses': history['losses'],
        'lrs': history['lrs'],
        'best_loss': best_loss,
        'best_epoch': best_epoch,
        'converged_epoch': len(history['losses']),
        'training_time': total_time
    }