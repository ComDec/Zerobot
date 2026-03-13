# RL + HIL-SERL Tutorial Code

This folder turns the core teaching code in `pdf/03_强化学习与HIL_SERL.pdf` into a small runnable project.

## What is included

- `env.py`: the proxy pipette environment from the PDF, with a max-step limit added so training scripts are easier to run.
- `policies.py`: heuristic policy and random policy.
- `replay_buffer.py`: a minimal replay buffer for off-policy RL.
- `networks.py`: the policy network and twin Q networks used by SAC.
- `sac.py`: a small, readable SAC implementation.
- `run_heuristic.py`: first runnable example from the PDF.
- `run_random_policy.py`: reward diagnosis with a random policy.
- `train_sac.py`: a minimal RL baseline on top of the proxy env.
- `evaluate_sac.py`: checkpoint evaluation.

## Suggested learning path

1. Read `hil_serl_tutorial/env.py`.
2. Read `hil_serl_tutorial/policies.py` and run the heuristic script.
3. Run the random policy script and compare it with the heuristic result.
4. Read `hil_serl_tutorial/replay_buffer.py` to understand off-policy data reuse.
5. Read `hil_serl_tutorial/networks.py` and `hil_serl_tutorial/sac.py` to see how SAC maps to this task.
6. Run `hil_serl_tutorial/train_sac.py` and then `hil_serl_tutorial/evaluate_sac.py`.

## Commands

Run from `/home/nvidia/xiwang/robot`:

```bash
python -m hil_serl_tutorial.run_heuristic
python -m hil_serl_tutorial.run_random_policy
python -m hil_serl_tutorial.train_sac --total-steps 6000 --eval-every 1000
python -m hil_serl_tutorial.evaluate_sac
python -m unittest tests.test_hil_serl_tutorial
```

## How this maps back to the PDF

- PDF section 7 -> `env.py`
- PDF section 8 -> `policies.py` + `run_heuristic.py`
- PDF section 9 -> `run_random_policy.py` + `train_sac.py`
- PDF section 4 -> `replay_buffer.py`, `networks.py`, `sac.py`

## Notes

- This is a teaching baseline, not a production robotics stack.
- The actor/learner split in the PDF is represented here in a single-process training script so the code stays small and easy to learn.
- The reward is still hand-designed, which is the exact limitation the PDF wants you to notice.
