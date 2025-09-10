from src.evaluation.ranking_metrics import precision_at_k, recall_at_k

def test_metrics_shapes():
    rec = [1,2,3,4,5]
    rel = [3,4,5,6]
    assert 0 <= precision_at_k(rec, rel, 3) <= 1
    assert 0 <= recall_at_k(rec, rel, 5) <= 1