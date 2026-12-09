# Bellman Equation & Optimization (Miran Nageh)

## Files
- `train_batch.py`: Function `train_batch` (Bellman target calculation, TD error, loss calculation, gradient clipping, and optimizer step).
- `test_train_batch.py`: 4 unit and integration tests. Run: `python test_train_batch.py`

## Bellman Equation
The target Q-value is calculated using the Bellman Equation:
$$Q_{\text{target}} = r + \gamma(1-d)\max_{a'}Q_{\text{target network}}(s',a')$$
- `current_q`: Calculated using `q_network(states_t).gather(1, actions_t)` to select the Q-value of the action actually taken.
- `target_q`: Calculated using the target network and the Bellman Equation.
- `torch.no_grad()`: Prevents gradient calculation through the target network.
- `done`: When `done = 1`, the future reward contribution becomes zero.

## TD Error
- TD Error measures the difference between the target and current Q-values.
- Formula: `td_error = target_q - current_q`.
- Returned as a detached tensor when `return_td_error=True`.
- Default behavior returns only the loss, maintaining compatibility with the training pipeline.

## Optimization
- Loss Function: `nn.MSELoss()` calculates the difference between current and target Q-values.
- Optimizer: Uses the optimizer passed to `train_batch` (e.g., `Adam`).
- Backpropagation: `loss.backward()` calculates gradients.
- Gradient Clipping: `nn.utils.clip_grad_norm_()` limits the gradient norm to `1.0` by default to help prevent exploding gradients.
- Weight Update: `optimizer.step()` updates the online Q-Network parameters.

## Input Validation
- Checks that the Replay Buffer contains at least `batch_size` samples.
- Validates that `gamma` is within the range `[0, 1]`.
- Raises `ValueError` for invalid inputs.

## Unit & Integration Tests
Four tests are implemented in `test_train_batch.py`:
1. `test_done_one_zeros_future_term`: Verifies that future rewards are ignored when an episode terminates.
2. `test_q_network_updates_while_target_network_stays_unchanged`: Verifies that the online Q-Network updates while the Target Network remains unchanged.
3. `test_loss_decreases_on_repeated_batch`: Checks that the loss decreases during repeated training.
4. `test_raises_when_buffer_has_fewer_than_batch_size`: Verifies error handling when the Replay Buffer has insufficient samples.

Run tests using:
```bash
python test_train_batch.py