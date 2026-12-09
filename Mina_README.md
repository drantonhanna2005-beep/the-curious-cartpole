# DQN Neural Network (Mina Amjad)

## Files
- `dqn.py`: class `DQN` (network, `forward`, `act`).
- `test_dqn.py`: 12 tests. Run: `python -m pytest test_dqn.py -v`

## Architecture
```
state (4) -> Linear(4,128) -> ReLU -> Linear(128,128) -> ReLU -> Linear(128,2)
```
- Input = 4: cart position, cart velocity, pole angle, pole angular velocity.
- Output = 2: Q(s, left) and Q(s, right). One forward pass gives the value of both actions.
- Hidden layers: learn a non-linear mapping from the state to action values.
- ReLU: adds non-linearity between layers, simple and trains well.
- No Softmax: Q-values are expected rewards, not probabilities, so they can be any number.
- `forward` takes one state `(4,)` or a batch `(B, 4)` and returns `(2,)` or `(B, 2)`.

## Epsilon-greedy: `act(state, epsilon)`
- With probability `epsilon`: random action (explore).
- Otherwise: action with the highest Q-value (exploit).
- `epsilon=0` is pure exploitation (used in validation), `epsilon=1` is pure exploration.
- Raises `ValueError` if `epsilon` is outside [0, 1] or if `state` is not a single state of shape `(4,)`.
- Uses `torch.no_grad()`, never changes the weights, returns an `int`.

## How the training code uses it
```python
q_network = DQN(state_dim, action_dim, hidden_dim=128)
action = q_network.act(state, epsilon)      # state (4,) -> 0 or 1
q = q_network(states)                       # (B, 4) -> (B, 2)
```

## Notes
- `load_model` in the PDF rebuilds `DQN` with the default `hidden_dim=128`, so save `hidden_dim` too when running the hyperparameter sweep.
- Tested on CPU only.
