import numpy as np

from claudio.wakeword.detector import room_hiss


def test_room_hiss_is_a_faint_fixed_hiss() -> None:
    a = room_hiss(16000, seed=1)
    assert a.dtype == np.int16 and a.shape == (16000,)
    dbfs = 20 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) / 32768)
    assert -71.0 <= dbfs <= -69.0
    assert np.array_equal(a, room_hiss(16000, seed=1))
    assert not np.array_equal(a, room_hiss(16000, seed=2))
