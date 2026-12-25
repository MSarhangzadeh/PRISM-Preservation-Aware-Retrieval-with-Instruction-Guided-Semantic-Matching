"""Round II unit tests: attribute parsing/preservation, projections, PDV-F, Chord, part masks."""
import torch
import torch.nn.functional as F

from prism.attributes.ontology import FAMILIES, FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import bhattacharyya, project_out, random_basis
from prism.retrieval.textual_inversion import pdv_f


def test_modified_families_and_requested_values():
    assert modified_families("is red and has longer sleeves") >= {"color", "sleeve"}
    r = requested("is sleeveless and black with a v-neck")
    assert FAMILIES["color"]["values"][r["color"]["values"][0]] == "black"
    assert FAMILIES["sleeve"]["values"][r["sleeve"]["values"][0]] == "no sleeves"
    assert FAMILIES["neckline"]["values"][r["neckline"]["values"][0]] == "a v-neck"
    assert requested("has longer sleeves")["sleeve"]["direction"] == 1
    assert requested("is shorter")["length"]["direction"] == -1
    assert "neckline" not in requested("is darker")  # no spurious single-letter 'v' matches


def test_bhattacharyya_bounds():
    p = torch.tensor([[0.2, 0.3, 0.5]])
    assert torch.allclose(bhattacharyya(p, p), torch.ones(1))
    q = torch.tensor([[1.0, 0.0, 0.0]])
    r = torch.tensor([[0.0, 1.0, 0.0]])
    assert float(bhattacharyya(q, r)) == 0.0


def test_project_out_removes_subspace_and_keeps_rest():
    g = torch.Generator().manual_seed(0)
    U = random_basis(32, 4, g, "cpu")
    x = F.normalize(torch.randn(5, 32, generator=g), dim=-1)
    y = project_out(x, U)
    assert float((y @ U).abs().max()) < 1e-5
    assert torch.allclose(y.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.allclose(project_out(x, None), x, atol=1e-6)


def test_attr_preservation_weights():
    from prism.attributes.components import attr_preservation

    class C:  # minimal cache stand-in
        extra = {"attr_bc": torch.tensor([[[1.0, 0.0], [0.5, 0.5]]])}  # Q=1,K=2,F=2

    keep_first = torch.tensor([[1.0, 0.0]])
    out = attr_preservation(C, keep_first)
    assert torch.allclose(out, torch.tensor([[1.0, 0.5]]))
    out_all = attr_preservation(C, torch.ones(1, 2))
    assert torch.allclose(out_all, torch.tensor([[0.5, 0.5]]))
    assert torch.allclose(attr_preservation(C, torch.zeros(1, 2)), torch.zeros(1, 2))  # no NaN on all-suppressed


def test_pdv_f_is_three_term_linear_score_in_ranking():
    g = torch.Generator().manual_seed(1)
    G = F.normalize(torch.randn(50, 16, generator=g), dim=-1)
    base, comp, img = (F.normalize(torch.randn(1, 16, generator=g), dim=-1) for _ in range(3))
    a_i, a_t, beta = 1.1, 1.0, 0.6
    q = pdv_f(base, comp, img, a_i, a_t, beta)
    lin = (1 - beta) * img + ((1 - beta) * a_i + beta * a_t) * comp + (beta - (1 - beta) * a_i - beta * a_t) * base
    assert torch.equal((q @ G.T).argsort(), (lin @ G.T).argsort())


def test_chord_reference_relative_term_zero_for_reference():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_stage1_v2 import chord_scores

    g = torch.Generator().manual_seed(2)
    G = F.normalize(torch.randn(10, 8, generator=g), dim=-1)
    img = G[3:4].clone()
    comp, base = (F.normalize(torch.randn(1, 8, generator=g), dim=-1) for _ in range(2))
    s0 = chord_scores(G, comp, base, img, 0.0)
    s1 = chord_scores(G, comp, base, img, 0.5)
    assert abs(float(s1[0, 3] - s0[0, 3])) < 1e-3  # reference itself gets no relative term


def test_part_mask_selects_requested_parts():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from r2_partmask_study import part_mask

    grid = torch.zeros(5, 256)
    grid[0, :10] = 1  # sleeve
    grid[1, 20:30] = 1  # neckline
    grid[4] = 0.0
    grid[4].view(16, 16)[4:12, 4:12] = 1  # garment rows 4..11
    assert float(part_mask(grid, {"sleeve"})[:10].min()) == 1 and float(part_mask(grid, {"sleeve"})[20:30].max()) == 0
    assert float(part_mask(grid, {"neckline"})[20:30].min()) == 1
    m_len = part_mask(grid, {"length"}).view(16, 16)
    assert float(m_len[11, 4:12].min()) == 1 and float(m_len[4, 4:12].max()) == 0  # bottom quarter only
    assert len(FAMILY_NAMES) == 8
