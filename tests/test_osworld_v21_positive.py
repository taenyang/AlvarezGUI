from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import check_osworld_v21_positive as controls


@pytest.mark.parametrize('before,after', [(0, 0), (.5, .25), (-.1, .15), (.9, 1.15), (0, .5), (0, float('nan'))])
def test_reject_wrong_delta_or_out_of_range(before, after):
    with pytest.raises(ValueError):
        controls.compare('example', before, after, .25)


def test_force_control_only_fills_six_blank_measurements(tmp_path):
    cells = {(i + 1, j): SimpleNamespace(text=str(i) if j == 0 else '') for i in range(8) for j in range(2)}
    cells[1, 1].text = '0.000'
    cells[3, 1].text = '9.790'
    table = SimpleNamespace(rows=range(9), cell=lambda i, j: cells[i, j])
    doc = Mock(tables=[None, table])
    metric = Mock()
    metric.Document.return_value = doc
    metric.score_young_modulus_report.side_effect = [.05, .05 + .8 * 6 * .1 / 13]
    result = controls.report_control(metric, 'source', 'reference', tmp_path)
    assert result['delta'] == pytest.approx(.8 * 6 * .1 / 13)
    metric.Document.assert_called_once_with('source')
    assert [cells[i, 1].text for i in range(1, 9)] == [
        '0.000', '4.895', '9.790', '14.685', '19.580', '24.475', '29.370', '34.265']
    doc.save.assert_called_once_with(tmp_path / 'forces.docx')
    with pytest.raises(ValueError, match='unexpected force row'):
        controls.report_control(metric, 'source', 'reference', tmp_path)
