from src.data import label_names, load_label_map, load_split


def test_label_map():
    lm = load_label_map()
    assert len(lm) == 15
    assert len(label_names()) == 15
    assert lm["12"]["zh"] == "股票"
    assert lm["8"]["zh"] == "科技"


def test_processed_splits_do_not_overlap():
    train, dev, test = load_split("train"), load_split("dev"), load_split("test")
    assert (len(train), len(dev), len(test)) == (43508, 4835, 10000)
    assert set(train["text"]).isdisjoint(set(dev["text"]))
    assert set(train["text"]).isdisjoint(set(test["text"]))
    assert set(dev["text"]).isdisjoint(set(test["text"]))
    assert train["label"].nunique() == 15


def test_train_has_no_conflicting_labels():
    train = load_split("train")
    assert train.groupby("text")["label"].nunique().max() == 1
