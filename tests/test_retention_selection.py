import numpy as np
import pytest
from ronald.training.selection import selection_score
from ronald.training.evaluation import component_retention


def test_background_collapse_is_not_selected():
    c={'selection':{'min_airway_dice':.78,'min_vessel_dice':.72}}
    m={'all/airway_dice':0.,'all/vessel_dice':0.,'all/nodule_foreground_leakage':0.}
    assert selection_score(m,c) is None
    m.update({'all/airway_dice':.8,'all/vessel_dice':.75,'all/nodule_foreground_leakage':.02})
    assert selection_score(m,c)==.98
    m['all/nodule_foreground_leakage']=None
    with pytest.raises(ValueError):selection_score(m,c)


def test_small_lost_component_not_hidden_by_big_one():
    n=np.zeros((8,8,8),bool);n[:3,:3,:3]=True;n[7,7,7]=True
    pred=np.zeros(n.shape,np.uint8);pred[7,7,7]=2
    r=component_retention(pred,np.zeros_like(pred),n)
    assert r['nodule_components']==2
    assert r['component_retention_min']==0
    assert r['component_retention_mean']==.5
    assert r['components_retained_95_fraction']==.5
