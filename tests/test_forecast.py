from src.data import log_returns
from src.filters import ema, ema_alpha, sma_cutoff
from src.forecast import realized_variance, walk_forward

H = 5


def test_no_training_target_overlaps_a_forecast():
    # Each block's last training day must be at least H days before its first
    # forecast day, so every training answer key (days s+1..s+H) already happened.
    r = log_returns("SPY")
    y = ema(r ** 2, ema_alpha(sma_cutoff(20)))
    _, blocks = walk_forward(y, realized_variance(r, H), h=H)
    for last_train, first_forecast in blocks:
        assert first_forecast - last_train >= H