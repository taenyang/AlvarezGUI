"""Synthetic visual-metric contracts; no release, torch or GPU required."""
import hashlib
from unittest.mock import Mock

import pytest

from scripts.check_osworld_v21_lpips import measure, verify_weight


def test_visual_weights_checked_before_loading(tmp_path):
    path = tmp_path / 'fixture.pth'
    path.write_bytes(b'fixture')
    digest = hashlib.sha256(b'fixture').hexdigest()
    verify_weight(path, digest)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='unexpected visual metric weight'):
        verify_weight(path, digest)


def test_style_requires_a_real_distance_for_both_pairs():
    pair = Mock(side_effect=[(1, 0, 1, None), (0.4, 0.7, 0.5, None)])
    result = measure(pair, 'black', 'white')
    assert result['same'] == {'style': 1, 'lpips': 0}
    assert result['different'] == {'style': 0.4, 'lpips': 0.7}
    pair.assert_called_with('black', 'white')


@pytest.mark.parametrize('other', [(0.3, None, 0.5, 0.2), (0.3, 0.5, 0.5, 0.2),
                                   (0.3, float('nan'), 0.5, None), (1, 0, 1, None)])
def test_fallback_nonfinite_and_constant_metrics_fail(other):
    with pytest.raises(RuntimeError):
        measure(Mock(side_effect=[(1, 0, 1, None), other]), 'black', 'white')
