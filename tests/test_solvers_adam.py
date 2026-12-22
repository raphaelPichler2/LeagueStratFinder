import torch


def test_fit_adam_state_pads_grown_input_layer():
    from solvers.ppo import _fit_adam_state
    small = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(small.parameters())
    small(torch.randn(4, 3)).sum().backward()
    opt.step()
    sd = opt.state_dict()
    big = torch.nn.Linear(5, 2)
    opt2 = torch.optim.Adam(big.parameters())
    opt2.load_state_dict(sd)
    _fit_adam_state(opt2)
    st = opt2.state[big.weight]
    assert st["exp_avg"].shape == (2, 5) and torch.all(st["exp_avg"][:, 3:] == 0)
    assert torch.allclose(st["exp_avg_sq"][:, :3], opt.state[small.weight]["exp_avg_sq"])
    assert torch.all(st["exp_avg_sq"][:, 3:] > 0)
    big(torch.randn(4, 5)).sum().backward()
    opt2.step()                                   # no shape error
