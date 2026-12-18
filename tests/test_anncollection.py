from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

import anndata as ad
from anndata.compat import CSArray, CSMatrix
from anndata.experimental.multi_files import AnnCollection

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData

_dense = lambda a: a.toarray() if isinstance(a, CSMatrix | CSArray) else a


@pytest.fixture
def adatas(request: pytest.FixtureRequest) -> tuple[AnnData, AnnData]:
    adata1 = ad.AnnData(X=request.param([[1, 2, 0], [4, 5, 0], [7, 8, 0]]))
    adata1.obs["a_test"] = ["a", "a", "b"]
    adata1.obsm["o_test"] = np.ones((adata1.n_obs, 2))

    adata2 = ad.AnnData(X=request.param([[1, 3, 0], [9, 8, 0]]))
    adata2.obs["a_test"] = ["c", "c"]
    adata2.obsm["o_test"] = np.zeros((adata2.n_obs, 2))

    return adata1, adata2


@pytest.mark.parametrize("adatas", [np.array, csr_matrix], indirect=True)
def test_full_selection(adatas: tuple[AnnData, AnnData]) -> None:
    dat = AnnCollection(adatas, index_unique="_")
    adt_concat = ad.concat(adatas, index_unique="_")

    # sorted selection from one adata
    dat_view = dat[:2, :2]
    for adata in (adatas[0], adt_concat):
        adt_view = adata[:2, :2]
        np.testing.assert_allclose(_dense(dat_view.X), _dense(adt_view.X))
        assert isinstance(o_test := adt_view.obsm["o_test"], np.ndarray)
        np.testing.assert_allclose(dat_view.obsm["o_test"], o_test)
        np.testing.assert_array_equal(dat_view.obs["a_test"], adt_view.obs["a_test"])

    # sorted and unsorted selection from 2 adatas
    rand_idxs = np.random.choice(dat.shape[0], 4, replace=False)
    for select in (slice(2, 5), [4, 2, 3], rand_idxs):
        dat_view = dat[select, :2]
        adt_view = adt_concat[select, :2]
        np.testing.assert_allclose(_dense(dat_view.X), _dense(adt_view.X))
        assert isinstance(o_test := adt_view.obsm["o_test"], np.ndarray)
        np.testing.assert_allclose(dat_view.obsm["o_test"], o_test)
        np.testing.assert_array_equal(dat_view.obs["a_test"], adt_view.obs["a_test"])

    # test duplicate selection
    idxs = [1, 2, 4, 4]
    dat_view = dat[idxs, :2]
    np.testing.assert_allclose(
        _dense(dat_view.X), np.array([[4, 5], [7, 8], [9, 8], [9, 8]])
    )


@pytest.mark.parametrize("adatas", [np.array, csr_matrix], indirect=True)
def test_creation(adatas: tuple[AnnData, AnnData]) -> None:
    adatas_inner = [adatas[0], adatas[1][:, :2].copy()]

    dat = AnnCollection(adatas_inner, join_vars="inner", index_unique="_")
    adt_concat = ad.concat(adatas_inner, index_unique="_")
    np.testing.assert_array_equal(dat.var_names, adt_concat.var_names)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    ("n", "n_other", "batch_size"),
    [
        pytest.param(5, 5, 2, id="short_last_batch"),
        pytest.param(6, 2, 4, id="other_axis_shorter_than_batch"),
    ],
)
def test_iterate_axis_drop_last(
    *, axis: Literal[0, 1], n: int, n_other: int, batch_size: int
) -> None:
    shape = (n, n_other) if axis == 0 else (n_other, n)
    dat = AnnCollection([ad.AnnData(np.ones(shape))])

    batches = list(dat.iterate_axis(batch_size, axis=axis, drop_last=True))

    # only the full batches, regardless of the other axis’ length
    assert [idx for _, idx in batches] == [
        list(range(i, i + batch_size)) for i in range(0, n - batch_size + 1, batch_size)
    ]
    assert all(batch.shape[axis] == batch_size for batch, _ in batches)


@pytest.mark.parametrize("adatas", [np.array], indirect=True)
def test_convert(adatas: tuple[AnnData, AnnData]) -> None:
    dat = AnnCollection(adatas, index_unique="_")

    le = LabelEncoder()
    le.fit(dat[:].obs["a_test"])

    obs_no_convert = dat[:].obs["a_test"]
    convert = dict(obs={"a_test": le.transform})
    dat.convert = convert
    np.testing.assert_array_equal(dat[:].obs["a_test"], le.transform(obs_no_convert))


@pytest.mark.parametrize("harmonize_dtypes", [False, True], ids=["raw", "harmonize"])
def test_obs_series_merge(*, harmonize_dtypes: bool) -> None:
    """Regression test for https://github.com/scverse/anndata/issues/1352."""
    adata1 = ad.AnnData(
        X=np.arange(4.0).reshape(2, 2),
        obs=pd.DataFrame(
            {
                "cat_same": pd.Categorical(["a", "b"], categories=["a", "b"]),
                "cat_diff": pd.Categorical(["a", "b"]),
                "cat_ord_same": pd.Categorical(
                    ["low", "high"], categories=["low", "high"], ordered=True
                ),
                "nullable_int": pd.array([1, pd.NA], dtype="Int64"),
                "num": [10, 20],
            },
            index=["c1", "c2"],
        ),
    )
    adata2 = ad.AnnData(
        X=np.arange(4.0, 8.0).reshape(2, 2),
        obs=pd.DataFrame(
            {
                "cat_same": pd.Categorical(["a", "b"], categories=["a", "b"]),
                "cat_diff": pd.Categorical(["b", "c"]),
                "cat_ord_same": pd.Categorical(
                    ["high", "low"], categories=["low", "high"], ordered=True
                ),
                "nullable_int": pd.array([3, 4], dtype="Int64"),
                "num": [30, 40],
            },
            # Repeated obs_names across objects to exercise index_unique + df/to_adata
            index=["c1", "c2"],
        ),
    )

    dat = AnnCollection(
        [adata1, adata2],
        join_obs=None,
        join_obsm=None,
        join_vars=None,
        index_unique="_",
        harmonize_dtypes=harmonize_dtypes,
    )

    # Single-object, multi-object sorted, and multi-object unsorted selections
    for key, expected_vals in [
        ("cat_same", ["a", "a"]),
        ("cat_diff", ["b", "a"]),
        ("cat_ord_same", ["high", "low"]),
        ("nullable_int", [3, 1]),
        ("num", [30, 10]),
    ]:
        single = dat[[0]].obs[key]
        multi = dat[[0, 2]].obs[key]
        reversed_sel = dat[[2, 0]].obs[key]
        assert isinstance(single, pd.Series)
        assert isinstance(multi, pd.Series)
        assert isinstance(reversed_sel, pd.Series)
        assert isinstance(multi.dtype, pd.CategoricalDtype) == key.startswith("cat_")
        assert reversed_sel.dtype == multi.dtype
        assert reversed_sel.tolist() == expected_vals

    assert dat[[0, 2]].obs["cat_diff"].cat.categories.tolist() == ["a", "b", "c"]
    assert dat[[0, 2]].obs["cat_ord_same"].cat.ordered
    assert dat[[0, 2]].obs["nullable_int"].dtype == pd.Int64Dtype()

    # DataFrame / to_adata conversion must align by position rather than stale indices
    df_rev = dat[[2, 0]].obs.df
    assert isinstance(df_rev, pd.DataFrame)
    assert df_rev.index.tolist() == ["c1_1", "c1_0"]
    assert df_rev["cat_diff"].tolist() == ["b", "a"]

    to_ad_view = dat[[2, 0]].to_adata(ignore_X=True, ignore_layers=True)
    assert to_ad_view.obs["cat_diff"].tolist() == ["b", "a"]
    to_ad_full = dat.to_adata()
    assert to_ad_full.obs["cat_diff"].tolist() == ["a", "b", "b", "c"]
    assert isinstance(to_ad_full.obs["cat_diff"].dtype, pd.CategoricalDtype)


def test_concat_arrays_series_edge_cases() -> None:
    from anndata._core.merge import concat_arrays

    rxers = [lambda x, fill_value=None, axis=None: x] * 2

    # Empty + non-empty categorical Series preserves unified categories
    s_empty = pd.Series(pd.Categorical([], categories=["a", "b"]))
    s_full = pd.Series(pd.Categorical(["b"], categories=["b", "c"]))
    res_cat = concat_arrays([s_empty, s_full], rxers)
    assert isinstance(res_cat, pd.Series)
    assert isinstance(res_cat.dtype, pd.CategoricalDtype)
    assert res_cat.cat.categories.tolist() == ["a", "b", "c"]
    assert res_cat.tolist() == ["b"]

    # Ordered categoricals with differing categories fall back to object Series
    s_ord1 = pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True))
    s_ord2 = pd.Series(pd.Categorical(["b", "c"], categories=["b", "c"], ordered=True))
    res_ord = concat_arrays([s_ord1, s_ord2], rxers, index=pd.Index(list("wxyz")))
    assert isinstance(res_ord, pd.Series)
    assert res_ord.dtype == object
    assert res_ord.index.tolist() == ["w", "x", "y", "z"]

    # Mixing Series and ndarray fails explicitly
    with pytest.raises(NotImplementedError, match=r"Cannot concatenate a Series"):
        concat_arrays([s_ord1, np.array(["x", "y"])], rxers)
