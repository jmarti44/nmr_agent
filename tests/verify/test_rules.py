"""Each rule V01-V11 has a pass and a fail fixture (SPEC §11.1)."""

import pytest

from src.schemas import (
    Candidate,
    EvidenceRef,
    FunctionalGroup,
    FunctionalGroupClaim,
    Nucleus,
    Peak,
    PeakAssignment,
    PeakRole,
    RuleStatus,
    SampleContext,
)
from src.verify.chem import parse_smiles
from src.verify.rules import (
    Ctx,
    v02_formula_match,
    v03_dou_consistency,
    v04_exact_mass,
    v05_proton_accounting,
    v06_c13_environment_count,
    v07_h_environment_count,
    v08_structure_demands_peaks,
    v09_peaks_explained,
    v10_claimed_groups,
)
from src.verify.verifier import verify_candidate, verify_candidates
from tests.verify.cases import CASES

ASPIRIN = CASES["aspirin"]


def ctx(case=ASPIRIN, smiles=None, table=None, context=None, claims=None, hyp_dou=None, assignments=None):
    parsed, why = parse_smiles(smiles or case.smiles)
    assert parsed is not None, why
    cand = Candidate(
        rank=1, smiles=parsed.canonical_smiles, rationale="t", assignments=assignments or [], confidence=0.5
    )
    return Ctx(
        table=table or case.table(),
        context=context or case.context(),
        parsed=parsed,
        candidate=cand,
        claims=claims,
        hypothesis_dou=hyp_dou,
    )


def cand(smiles, rank=1, conf=0.5):
    return Candidate(rank=rank, smiles=smiles, rationale="t", assignments=[], confidence=conf)


# ---- V01 ------------------------------------------------------------------------------------------------


def test_v01_pass_and_fail():
    ok = verify_candidate(ASPIRIN.table(), cand(ASPIRIN.smiles), ASPIRIN.context())
    assert ok.rules[0].rule_id.startswith("V01") and ok.rules[0].status == RuleStatus.PASS
    for bad in ("C1CC", "not a smiles", "*CC", "C[N+](C)(C)C"):
        v = verify_candidate(ASPIRIN.table(), cand(bad), ASPIRIN.context())
        assert v.status == "rejected" and v.rules[0].status == RuleStatus.FAIL, bad
        assert v.canonical_smiles is None and v.verifier_score == 0.0


def test_v01_multiple_fragments_warn():
    v = verify_candidate(ASPIRIN.table(), cand("CC(=O)Oc1ccccc1C(=O)O.O"), ASPIRIN.context())
    assert v.rules[0].status == RuleStatus.WARN


# ---- V02 / V03 / V04 ------------------------------------------------------------------------------------


def test_v02():
    assert v02_formula_match(ctx()).status == RuleStatus.PASS
    assert v02_formula_match(ctx(smiles="CCOC(C)=O")).status == RuleStatus.FAIL  # wrong formula
    no_formula = SampleContext()
    assert v02_formula_match(ctx(context=no_formula)).status == RuleStatus.SKIPPED


def test_v02_failure_is_hard_and_stops_the_ledger():
    v = verify_candidate(ASPIRIN.table(), cand("CCOC(C)=O"), ASPIRIN.context())
    assert v.status == "rejected" and v.verifier_score == 0.0
    assert v.rules[-1].rule_id.startswith("V02")  # nothing after the hard failure


def test_v03_with_formula_and_with_model_dou():
    assert v03_dou_consistency(ctx()).status == RuleStatus.PASS
    no_formula = SampleContext()
    r = v03_dou_consistency(ctx(context=no_formula, hyp_dou=3))  # aspirin is 6
    assert r.status == RuleStatus.FAIL and r.severity == "soft"
    assert v03_dou_consistency(ctx(context=no_formula, hyp_dou=6)).status == RuleStatus.PASS
    assert v03_dou_consistency(ctx(context=no_formula)).status == RuleStatus.SKIPPED


@pytest.mark.parametrize(
    "smiles,dou",
    [("CC(=O)Oc1ccccc1C(=O)O", 6), ("c1ccccc1", 4), ("CCO", 0), ("CCCCl", 0), ("c1ccncc1", 4),
     ("CS(C)=O", 0), ("CS(C)(=O)=O", 0), ("O=[N+]([O-])c1ccccc1", 5), ("CC#N", 2), ("C=C=C", 2),
     # bridged polycyclics: CalcNumRings over-counts these
     ("CC1CCC2CC1C2(C)C", 2), ("C1C2CC3CC1CC(C2)C3", 3), ("C12C3C4C1C5C2C3C45", 5),
     ("CC1(C)C2CC3OC3(C)C1C2", 3), ("C=C1C(O)CC2CC1C2(C)C", 3), ("CC1(C)C2CCC1(C)C(=O)C2", 3),
     ("C1CCC2CCCCC2C1", 2)],
)  # fmt: skip
def test_structural_dou_matches_formula_dou(smiles, dou):
    from src.schemas import degree_of_unsaturation
    from src.verify.chem import formula_counts

    p, _ = parse_smiles(smiles)
    assert p.dou == dou == degree_of_unsaturation(formula_counts(p.mol))


def test_v04():
    assert v04_exact_mass(ctx()).status == RuleStatus.SKIPPED
    ok = SampleContext(molecular_formula="C9H8O4", observed_exact_mass=180.0423)
    assert v04_exact_mass(ctx(context=ok)).status == RuleStatus.PASS
    bad = SampleContext(molecular_formula="C9H8O4", observed_exact_mass=180.0600)
    assert v04_exact_mass(ctx(context=bad)).status == RuleStatus.FAIL


# ---- V05 ------------------------------------------------------------------------------------------------


def test_v05_pass_fail_skipped():
    assert v05_proton_accounting(ctx()).status == RuleStatus.PASS
    t = ASPIRIN.table()
    t.peaks[5].integral = 6.0  # methyl now claims 6 H: sum 9 > 8 + tolerance
    r = v05_proton_accounting(ctx(table=t))
    assert r.status == RuleStatus.FAIL and r.severity == "hard"
    no_int = ASPIRIN.table()
    for p in no_int.peaks:
        p.integral = None
    assert v05_proton_accounting(ctx(table=no_int)).status == RuleStatus.SKIPPED


def test_v05_unobserved_exchangeable_proton_is_allowed():
    t = ASPIRIN.table()
    t.peaks = [p for p in t.peaks if p.id != 1]  # carboxylic OH not observed
    assert v05_proton_accounting(ctx(table=t)).status == RuleStatus.PASS


def test_v05_soft_without_formula_and_assignment_mismatch_warns():
    r = v05_proton_accounting(ctx(context=SampleContext()))
    assert r.severity == "soft"
    assigns = [PeakAssignment(peak_id=6, proton_count=3, environment="CH3")]
    assert v05_proton_accounting(ctx(assignments=assigns)).status == RuleStatus.WARN


def test_v05_counts_impurity_tagged_peak_as_possible_analyte():
    t = CASES["ethyl_acetate"].table()
    t.peaks[1].role = PeakRole.IMPURITY_SUSPECT  # the 2.05 acetyl singlet, tagged as ethyl acetate impurity
    c = CASES["ethyl_acetate"]
    assert v05_proton_accounting(ctx(c, table=t)).status == RuleStatus.PASS


# ---- V06 / V07 ------------------------------------------------------------------------------------------


def test_v06():
    assert v06_c13_environment_count(ctx()).status == RuleStatus.PASS
    few = ASPIRIN.table()
    few.peaks = [p for p in few.peaks if p.nucleus == Nucleus.H1 or p.id <= 8]  # 2 carbons observed
    assert v06_c13_environment_count(ctx(table=few)).status == RuleStatus.FAIL
    no_c = ASPIRIN.table(with_c=False)
    assert v06_c13_environment_count(ctx(table=no_c)).status == RuleStatus.SKIPPED


def test_v06_symmetry_is_respected():
    c = CASES["benzonitrile"]  # 5 distinct carbons out of 7
    assert v06_c13_environment_count(ctx(c)).status == RuleStatus.PASS


def test_v07():
    assert v07_h_environment_count(ctx()).status == RuleStatus.PASS
    t = ASPIRIN.table()
    base = t.peaks[5]
    for i in range(7):  # 5 + 7 non-exchangeable signals vs 5 environments
        t.peaks.append(base.model_copy(update={"id": 100 + i, "shift_ppm": 1.0 + i * 0.1}))
    assert v07_h_environment_count(ctx(table=t)).status == RuleStatus.FAIL


# ---- V08 ------------------------------------------------------------------------------------------------


def test_v08_pass():
    assert v08_structure_demands_peaks(ctx()).status == RuleStatus.PASS


def test_v08_missing_aldehyde_proton_is_a_hard_failure_in_cdcl3_with_formula():
    c = CASES["benzaldehyde"]
    t = c.table()
    t.peaks = [p for p in t.peaks if p.shift_ppm != 10.00]
    r = v08_structure_demands_peaks(ctx(c, table=t))
    assert r.status == RuleStatus.FAIL and r.severity == "hard"
    # Without a formula the same omission is only soft.
    r2 = v08_structure_demands_peaks(ctx(c, table=t, context=SampleContext(solvent="CDCl3")))
    assert r2.status == RuleStatus.FAIL and r2.severity == "soft"


def test_v08_missing_carboxylic_acid_proton_only_warns_and_is_waived_after_d2o_exchange():
    """A listed COOH proton is rare in real peak lists: its absence must not reject or block acceptance."""
    t = ASPIRIN.table()
    t.peaks = [p for p in t.peaks if p.id != 1]
    r = v08_structure_demands_peaks(ctx(table=t))
    assert r.status == RuleStatus.WARN and r.severity == "soft" and "carboxylic_acid" in r.message
    waived = ASPIRIN.context(d2o_exchange_performed=True)
    assert v08_structure_demands_peaks(ctx(table=t, context=waived)).status == RuleStatus.PASS


def test_true_acid_without_its_proton_is_accepted_with_a_warning_in_cdcl3_and_dmso():
    benzoic = CASES["benzoic_acid_no_cooh"]
    for solvent in ("CDCl3", "DMSO-d6"):
        case = type(benzoic)(**{**benzoic.__dict__, "solvent": solvent})
        v = verify_candidate(case.table(), cand(case.smiles), case.context(), use_model_confidence=False)
        v08 = next(r for r in v.rules if r.rule_id.startswith("V08"))
        assert v.status == "accepted" and v08.status == RuleStatus.WARN, (solvent, v.status, v08.message)
        assert v.verifier_score == pytest.approx(0.85)  # one WARN, nothing else


def test_acid_proton_and_carbonyl_carbon_both_missing_is_a_fail():
    """The warning is only for the proton: without the 13C carbonyl either, the acid is unsupported."""
    benzoic = CASES["benzoic_acid_no_cooh"]
    t = benzoic.table()
    t.peaks = [p for p in t.peaks if p.shift_ppm != 172.6]
    v = verify_candidate(t, cand(benzoic.smiles), benzoic.context(), use_model_confidence=False)
    v08 = next(r for r in v.rules if r.rule_id.startswith("V08"))
    assert v08.status == RuleStatus.FAIL and v.status == "flagged"
    assert not any(r.severity == "hard" and r.status == RuleStatus.FAIL for r in v.rules)


def test_v08_missing_13c_carbonyl_is_soft_fail():
    c = CASES["acetophenone"]
    t = c.table()
    t.peaks = [p for p in t.peaks if p.shift_ppm != 198.1]
    r = v08_structure_demands_peaks(ctx(c, table=t))
    assert r.status == RuleStatus.FAIL and r.severity == "soft" and "ketone" in r.message


def test_v08_soft_only_13c_evidence_only_warns():
    """c_alpha_nitrogen rests on thin sourcing (SPEC §8.3): a miss must not count as a soft FAIL."""
    from tests.verify.cases import Case

    ethylamine = Case(
        "ethylamine", "CCN", "C2H7N", "CDCl3",
        [(2.68, "q", 2, False), (1.10, "t", 3, False), (1.20, "br", 2, True)],
        [18.4],  # the C-N carbon (about 36.7) is not listed
    )  # fmt: skip
    r = v08_structure_demands_peaks(ctx(ethylamine))
    assert r.status == RuleStatus.WARN and "c_alpha_nitrogen" in r.message
    ethylamine.c.append(36.7)
    assert v08_structure_demands_peaks(ctx(ethylamine)).status == RuleStatus.PASS


def test_unreferenced_axis_widens_tolerances():
    from tests.verify.cases import Case

    pentane = Case(
        "pentane", "CCCCC", "C5H12", "CDCl3",
        [(1.80, "t", 6, False), (1.30, "m", 6, False)],
        [],
    )  # fmt: skip
    # 1.80 is 0.1 above the CH2 limit (1.7) and beyond the 0.05 slack; an unreferenced axis allows 0.1 more.
    assert v09_peaks_explained(ctx(pentane)).status == RuleStatus.FAIL
    assert (
        v09_peaks_explained(ctx(pentane, table=pentane.table(referencing="uncorrected"))).status
        == RuleStatus.PASS
    )


# ---- V09 ------------------------------------------------------------------------------------------------


def test_v09_pass_and_fail():
    assert v09_peaks_explained(ctx(CASES["ethyl_acetate"])).status == RuleStatus.PASS
    t = CASES["ethyl_acetate"].table()
    t.peaks.append(Peak(id=50, nucleus=Nucleus.H1, shift_ppm=9.5, integral=0.0))
    r = v09_peaks_explained(ctx(CASES["ethyl_acetate"], table=t))
    assert r.status == RuleStatus.FAIL and r.evidence["unexplained_peak_ids"] == [50]


def test_v09_exchangeable_flag_requires_an_exchangeable_proton_in_the_structure():
    t = CASES["ethyl_acetate"].table()
    t.peaks[
        0
    ].exchangeable_hint = True  # the OCH2 quartet labelled exchangeable: nothing in ethyl acetate exchanges
    assert v09_peaks_explained(ctx(CASES["ethyl_acetate"], table=t)).status == RuleStatus.FAIL


def test_v09_warns_when_claims_cite_solvent_peaks():
    c = CASES["ethyl_acetate"]
    t = c.table()
    t.peaks[1].role = PeakRole.SOLVENT
    claim = FunctionalGroupClaim(
        group=FunctionalGroup.ESTER,
        present=True,
        confidence=0.9,
        evidence=EvidenceRef(peak_ids=[2], note="x"),
    )
    r = v09_peaks_explained(ctx(c, table=t, claims=[claim]))
    assert r.status in (RuleStatus.WARN, RuleStatus.FAIL)
    assert r.evidence["tainted_evidence_peak_ids"] == [2]


# ---- V10 ------------------------------------------------------------------------------------------------


def _claim(group, present, ids):
    return FunctionalGroupClaim(
        group=group, present=present, confidence=0.9, evidence=EvidenceRef(peak_ids=ids, note="x")
    )


def test_v10_skipped_without_claims_and_pass_with_good_claims():
    assert v10_claimed_groups(ctx()).status == RuleStatus.SKIPPED
    good = [_claim(FunctionalGroup.CARBOXYLIC_ACID, True, [1]), _claim(FunctionalGroup.ALDEHYDE, False, [])]
    assert v10_claimed_groups(ctx(claims=good)).status == RuleStatus.PASS


def test_v10_fails_for_each_kind_of_inconsistency():
    absent = [_claim(FunctionalGroup.ALDEHYDE, True, [2])]  # claimed present, not in aspirin
    assert v10_claimed_groups(ctx(claims=absent)).status == RuleStatus.FAIL
    present = [_claim(FunctionalGroup.ESTER, False, [])]  # claimed absent, aspirin has an ester
    assert v10_claimed_groups(ctx(claims=present)).status == RuleStatus.FAIL
    wrong_peak = [_claim(FunctionalGroup.CARBOXYLIC_ACID, True, [6])]  # methyl singlet cited for COOH
    assert v10_claimed_groups(ctx(claims=wrong_peak)).status == RuleStatus.FAIL


# ---- V11 + scoring --------------------------------------------------------------------------------------


def test_v11_merges_duplicate_connectivity_and_ranks_by_final_confidence():
    out = verify_candidates(
        ASPIRIN.table(),
        [cand("OC(=O)c1ccccc1OC(C)=O", rank=2, conf=0.9), cand(ASPIRIN.smiles, rank=1, conf=0.8)],
        ASPIRIN.context(),
    )
    assert len(out) == 1 and out[0].candidate.rank == 1
    v11 = out[0].rules[-1]
    assert v11.rule_id.startswith("V11") and "2" in v11.message


def test_scoring_matches_the_spec():
    out = verify_candidates(ASPIRIN.table(), [cand(ASPIRIN.smiles, conf=0.9)], ASPIRIN.context())[0]
    assert out.verifier_score == 1.0 and out.status == "accepted"
    assert out.final_confidence == pytest.approx(0.85 * 1.0 + 0.15 * 0.9, abs=1e-4)  # SPEC example: 0.985
    # One soft FAIL multiplies by 0.6; a critical soft fail (V08) means flagged, not accepted.
    wrong = verify_candidates(ASPIRIN.table(), [cand("COC(=O)c1ccccc1C(=O)O", conf=0.5)], ASPIRIN.context())[
        0
    ]
    assert wrong.status == "flagged" and wrong.verifier_score < 0.6
    rejected = verify_candidates(ASPIRIN.table(), [cand("CCO", conf=1.0)], ASPIRIN.context())[0]
    assert rejected.status == "rejected" and rejected.final_confidence == pytest.approx(0.15)


# ---- functional-group verification ----------------------------------------------------------------------


def test_verify_functional_groups_uses_confirmation_ranges_and_top_candidate():
    from src.verify.verifier import verify_functional_groups

    table = ASPIRIN.table()
    top = verify_candidates(table, [cand(ASPIRIN.smiles)], ASPIRIN.context())[0]
    claims = [
        _claim(
            FunctionalGroup.CARBOXYLIC_ACID, True, [1]
        ),  # 12.95: inside the 10-14 union, outside the 11-12 confirmation range
        _claim(FunctionalGroup.AROMATIC_RING, True, [2, 3]),  # 7.95 and 7.64: inside 6.8-8.0
        _claim(FunctionalGroup.ALDEHYDE, True, [6]),  # methyl singlet cited for an aldehyde
        _claim(FunctionalGroup.NITRO, True, [2]),  # no shift rule exists for nitro
    ]
    out = {v.group: v for v in verify_functional_groups(table, claims, top, ASPIRIN.context())}
    assert (
        out[FunctionalGroup.CARBOXYLIC_ACID].supported_by_shifts == RuleStatus.WARN
    )  # in union, outside intersection
    assert out[FunctionalGroup.AROMATIC_RING].supported_by_shifts == RuleStatus.PASS
    assert out[FunctionalGroup.ALDEHYDE].supported_by_shifts == RuleStatus.FAIL
    assert out[FunctionalGroup.NITRO].supported_by_shifts == RuleStatus.SKIPPED
    assert out[FunctionalGroup.AROMATIC_RING].present_in_top_candidate is True
    assert out[FunctionalGroup.ALDEHYDE].present_in_top_candidate is False


def test_verify_functional_groups_without_an_accepted_top_candidate():
    from src.verify.verifier import verify_functional_groups

    rejected = verify_candidates(ASPIRIN.table(), [cand("CCO")], ASPIRIN.context())[0]
    out = verify_functional_groups(
        ASPIRIN.table(), [_claim(FunctionalGroup.AROMATIC_RING, True, [2])], rejected, ASPIRIN.context()
    )
    assert out[0].present_in_top_candidate is None


# ---- catch-all slots, additive substituents, V07 overlap, status wording, empty InChIKey ----


def _spectrum(shifts, solvent="CDCl3"):
    from src.schemas import PeakTable, Solvent

    peaks = [Peak(id=i + 1, nucleus=Nucleus.H1, shift_ppm=s, integral=1.0) for i, s in enumerate(shifts)]
    return PeakTable(peaks=peaks, solvent=Solvent(solvent))


def test_unclassified_environments_cannot_explain_every_peak():
    """One S or F atom must not explain a spectrum with peaks at 11.5, 10.0, 7.8 and 7.5 ppm."""
    t = _spectrum([11.5, 10.0, 7.8, 7.5])
    for smiles in ("CCCCCCC", "CSCCCCC", "FCCCCCC"):
        r = v09_peaks_explained(ctx(smiles=smiles, table=t, context=SampleContext()))
        assert r.status == RuleStatus.FAIL, smiles
    # CSCCCCC has two unclassified environments (S-CH3 and S-CH2), so exactly two peaks can use the catch-all
    r = v09_peaks_explained(ctx(smiles="CSCCCCC", table=t, context=SampleContext()))
    assert len(r.evidence["unexplained_peak_ids"]) == 2 and len(r.evidence["catch_all_peak_ids"]) == 2
    r = v09_peaks_explained(ctx(smiles="FCCCCCC", table=t, context=SampleContext()))
    assert len(r.evidence["unexplained_peak_ids"]) == 3 and len(r.evidence["catch_all_peak_ids"]) == 1


def test_true_sulfur_and_fluorine_spectra_still_pass_v09():
    for name in ("thioanisole", "1_fluorohexane", "1_2_epoxybutane"):
        c = CASES[name]
        assert v09_peaks_explained(ctx(c)).status == RuleStatus.PASS, name


@pytest.mark.parametrize(
    "name", ["ethyl_bromide", "1_bromobutane", "benzyl_alcohol", "benzylamine", "1_2_epoxybutane"]
)
def test_beta_and_multi_substituent_structures_pass_v08_and_v09(name):
    c = CASES[name]
    for rule in (v08_structure_demands_peaks, v09_peaks_explained):
        r = rule(ctx(c))
        assert r.status == RuleStatus.PASS, (name, r.rule_id, r.message)


def test_additive_range_is_derived_from_the_single_substituent_ranges():
    from src.verify.chem import h_environments
    from src.verify.rules import env_hull

    p, _ = parse_smiles("NCc1ccccc1")
    env = next(e for e in h_environments(p.mol) if e.n_h == 2 and not e.exchangeable and e.mods)
    assert set(env.mods) == {"h_alpha_amine", "h_benzylic"}
    lo, hi = env_hull(env)
    from src.verify.shift_tables import H_RULES

    amine, benzylic = H_RULES["h_alpha_amine"], H_RULES["h_benzylic"]
    assert lo == min(amine.lo, benzylic.lo)
    assert hi == pytest.approx(1.7 + (amine.hi - 1.7) + (benzylic.hi - 1.7))
    single, _ = parse_smiles("CCN")
    assert all(env_hull(e) is None for e in h_environments(single.mol))  # one substituent: its own range only


def test_v07_fewer_signals_than_environments_is_not_penalised():
    for name in ("nonadecane", "1_octanol", "2_methylnaphthalene"):
        r = v07_h_environment_count(ctx(CASES[name]))
        assert r.status == RuleStatus.PASS, (name, r.message)
    r = v07_h_environment_count(ctx(CASES["nonadecane"]))
    assert "fewer signals" in r.message


def test_v07_clearly_too_many_signals_still_fails():
    t = ASPIRIN.table()
    base = t.peaks[5]
    for i in range(4):
        t.peaks.append(base.model_copy(update={"id": 100 + i, "shift_ppm": 1.0 + i * 0.1}))
    assert v07_h_environment_count(ctx(table=t)).status == RuleStatus.FAIL


def test_chalcone_carbonyl_near_190_satisfies_the_ketone_evidence():
    r = v08_structure_demands_peaks(ctx(CASES["chalcone"]))
    assert r.status == RuleStatus.PASS, r.message
    from src.verify.shift_tables import C_RULES

    k = C_RULES["c_ketone"]
    assert (k.lo, k.hi, k.confirm) == (175, 220, (195, 220))


def test_empty_inchikey_never_merges_candidates(monkeypatch):
    from rdkit import Chem

    monkeypatch.setattr(Chem, "MolToInchiKey", lambda mol: "")
    out = verify_candidates(
        ASPIRIN.table(),
        [cand("CCO", rank=1), cand("CCCO", rank=2), cand(ASPIRIN.smiles, rank=3)],
        ASPIRIN.context(),
    )
    assert len(out) == 3 and all(v.inchikey is None for v in out)


def test_accepted_status_is_documented_as_consistency_not_correctness():
    from src.schemas import VerifiedCandidate

    desc = VerifiedCandidate.model_json_schema()["properties"]["status"]["description"]
    assert "consistent with the supplied data" in desc and "NOT mean" in desc


# ---- claims describe one candidate (the model's first) ---------------------------------------------------

ISOMER_SMILES = "COC(=O)c1ccccc1C(=O)O"  # same formula as aspirin, no acetyl group


def _claims_about_the_isomer():
    """True of the isomer, false of aspirin: 'no acetyl group', plus an aromatic ring."""
    return [_claim(FunctionalGroup.ACETYL, False, []), _claim(FunctionalGroup.AROMATIC_RING, True, [2, 3])]


def _v10(v):
    return next(r for r in v.rules if r.rule_id.startswith("V10"))


def test_claims_about_the_first_candidate_do_not_penalise_the_second():
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ISOMER_SMILES, rank=1), cand(ASPIRIN.smiles, rank=2)],
        ASPIRIN.context(),
        claims=_claims_about_the_isomer(),
    )
    by_rank = {v.candidate.rank: v for v in out}
    assert _v10(by_rank[1]).status == RuleStatus.PASS
    assert _v10(by_rank[2]).status == RuleStatus.SKIPPED
    assert "claims describe candidate 1" in _v10(by_rank[2]).message
    assert by_rank[2].verifier_score == 1.0 and by_rank[2].status == "accepted"


def test_a_failed_claim_check_is_reported_but_never_changes_the_score():
    """V10 describes one candidate only, so it must not move a score (review P5-1)."""
    v = verify_candidate(
        ASPIRIN.table(), cand(ASPIRIN.smiles), ASPIRIN.context(), claims=_claims_about_the_isomer()
    )
    assert _v10(v).status == RuleStatus.FAIL
    assert v.verifier_score == 1.0 and v.status == "accepted"


def test_a_wrong_claim_about_rank_1_does_not_demote_a_data_consistent_first_answer():
    """Pilot case 30106149: the true rank 1 fell below unchecked isomers because of one wrong claim."""
    wrong = [_claim(FunctionalGroup.ACETYL, False, [])]  # aspirin has an acetyl group
    meta = "CC(=O)Oc1cccc(C(=O)O)c1"
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ASPIRIN.smiles, rank=1), cand(meta, rank=2)],
        ASPIRIN.context(),
        claims=wrong,
        use_model_confidence=False,
    )
    assert [v.candidate.rank for v in out] == [1, 2]
    assert [v.verifier_score for v in out] == [1.0, 1.0]
    assert _v10(out[0]).status == RuleStatus.FAIL  # still reported


def test_v10_still_fails_when_the_first_candidate_contradicts_its_own_claims():
    wrong = [_claim(FunctionalGroup.ACETYL, False, [])]  # aspirin has an acetyl group
    out = verify_candidates(ASPIRIN.table(), [cand(ASPIRIN.smiles, rank=1)], ASPIRIN.context(), claims=wrong)
    assert _v10(out[0]).status == RuleStatus.FAIL and "claimed absent but present" in _v10(out[0]).message


def test_claims_rank_selects_which_candidate_the_claims_apply_to():
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ASPIRIN.smiles, rank=1), cand(ISOMER_SMILES, rank=2)],
        ASPIRIN.context(),
        claims=_claims_about_the_isomer(),
        claims_rank=2,
    )
    by_rank = {v.candidate.rank: v for v in out}
    assert _v10(by_rank[1]).status == RuleStatus.SKIPPED and _v10(by_rank[2]).status == RuleStatus.PASS


def test_without_claims_nothing_changes():
    out = verify_candidates(ASPIRIN.table(), [cand(ASPIRIN.smiles)], ASPIRIN.context())
    assert _v10(out[0]).status == RuleStatus.SKIPPED and _v10(out[0]).message == "no model claims to check"


# ---- exactly one candidate carries the claims; a merged duplicate does not lose them ---------------------


def test_two_candidates_with_the_same_rank_cannot_both_carry_the_claims():
    """The pipeline rejects duplicate ranks, but the verifier must not depend on that."""
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ISOMER_SMILES, rank=1), cand(ASPIRIN.smiles, rank=1)],
        ASPIRIN.context(),
        claims=_claims_about_the_isomer(),
    )
    assert sum(v.claims_checked for v in out) == 1
    assert sum(_v10(v).status != RuleStatus.SKIPPED for v in out) == 1


def test_claims_checked_marks_the_one_candidate_the_claims_were_applied_to():
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ISOMER_SMILES, rank=1), cand(ASPIRIN.smiles, rank=2)],
        ASPIRIN.context(),
        claims=_claims_about_the_isomer(),
    )
    assert {v.candidate.rank: v.claims_checked for v in out} == {1: True, 2: False}
    none = verify_candidates(ASPIRIN.table(), [cand(ASPIRIN.smiles)], ASPIRIN.context())
    assert not any(v.claims_checked for v in none)


def test_when_the_claimed_candidate_repeats_an_earlier_structure_the_kept_candidate_is_checked():
    contradicting = [_claim(FunctionalGroup.METHOXY, False, [])]  # the isomer has a methoxy group
    out = verify_candidates(
        ASPIRIN.table(),
        [cand(ISOMER_SMILES, rank=1), cand(ASPIRIN.smiles, rank=2), cand(ISOMER_SMILES, rank=3)],
        ASPIRIN.context(),
        claims=contradicting,
        claims_rank=3,
    )
    by_rank = {v.candidate.rank: v for v in out}
    assert set(by_rank) == {1, 2}  # rank 3 merged into rank 1
    assert by_rank[1].claims_checked and _v10(by_rank[1]).status == RuleStatus.FAIL
    assert "claimed absent but present" in _v10(by_rank[1]).message
    assert not by_rank[2].claims_checked and _v10(by_rank[2]).status == RuleStatus.SKIPPED


def test_an_invalid_claimed_candidate_still_carries_the_claims_marker():
    out = verify_candidates(
        ASPIRIN.table(),
        [cand("C1CC", rank=1), cand(ASPIRIN.smiles, rank=2)],
        ASPIRIN.context(),
        claims=_claims_about_the_isomer(),
    )
    by_rank = {v.candidate.rank: v for v in out}
    assert by_rank[1].status == "rejected" and by_rank[1].claims_checked and not by_rank[2].claims_checked


def test_too_many_13c_signals_block_acceptance_of_the_para_isomer_but_not_aspirin():
    """4-acetoxybenzoic acid has 7 distinct carbons; aspirin's 9 observed signals cannot come from it."""
    aspirin = verify_candidate(ASPIRIN.table(), cand(ASPIRIN.smiles), ASPIRIN.context())
    para = verify_candidate(ASPIRIN.table(), cand("CC(=O)Oc1ccc(C(=O)O)cc1"), ASPIRIN.context())
    v06 = next(r for r in para.rules if r.rule_id.startswith("V06"))
    assert v06.status == RuleStatus.FAIL and v06.evidence["blocking"] is True
    assert aspirin.status == "accepted" and para.status == "flagged"


def test_too_many_13c_signals_do_not_block_when_stereochemistry_is_unspecified():
    """A flat polyol SMILES under-counts carbon environments (inositols in NMRShiftDB2): warn only."""
    from src.schemas import Nucleus, Peak, PeakTable, SampleContext

    peaks = [Peak(id=i, nucleus=Nucleus.C13, shift_ppm=70.0 + i) for i in range(1, 5)]
    table = PeakTable(peaks=peaks)
    v = verify_candidate(table, cand("OC1C(O)C(O)C(O)C(O)C1O"), SampleContext())
    v06 = next(r for r in v.rules if r.rule_id.startswith("V06"))
    assert v06.status == RuleStatus.FAIL
    assert v06.evidence["too_many"] is True and v06.evidence["blocking"] is False


# ---- V05: a real peak the normalizer left tagged as solvent / water / reference --------------------------

C20H34O = "CC(C)[C@@H]1CC[C@@]2(O)[C@@H]3[C@@H]4[C@@H](CC[C@@H]4C)[C@]3(C)CC[C@@]12C"


def _tagged_case(analyte, tagged, solvent="CDCl3", formula="C20H34O", smiles=C20H34O):
    """A table with the given analyte integrals (1H) and (shift, role, integral) tagged peaks."""
    peaks = [
        Peak(id=i, nucleus=Nucleus.H1, shift_ppm=3.0 - 0.1 * i, integral=v) for i, v in enumerate(analyte, 1)
    ]
    for shift, role, integral in tagged:
        peaks.append(
            Peak(id=len(peaks) + 1, nucleus=Nucleus.H1, shift_ppm=shift, integral=integral, role=role)
        )
    from src.schemas import PeakTable

    table = PeakTable(peaks=peaks, solvent=solvent)
    return ctx(smiles=smiles, table=table, context=SampleContext(molecular_formula=formula, solvent=solvent))


def test_v05_warns_instead_of_failing_when_a_solvent_tagged_peak_completes_the_count():
    """C20H34O has one OH, so V05 allows [32, 35]; the analytes sum to 31 and the 3 H peak makes 34."""
    c = _tagged_case([10, 10, 6, 5], [(7.27, PeakRole.SOLVENT, 3.0)])
    r = v05_proton_accounting(c)
    assert r.status == RuleStatus.WARN and r.severity == "hard"
    assert "passes only if the 1H peak at 7.27 ppm tagged solvent is analyte" in r.message
    assert r.evidence["tagged_peaks_needed"] == [
        {"peak_id": 5, "shift_ppm": 7.27, "role": "solvent", "integral": 3.0}
    ]
    assert r.evidence["integral_sum"] == 31 and r.evidence["integral_sum_with_tagged"] == 34


def test_v05_names_every_tagged_peak_it_needs_and_prefers_the_smallest_set():
    two = _tagged_case([10, 10, 5, 4], [(7.27, PeakRole.SOLVENT, 2.0), (1.56, PeakRole.WATER, 3.0)])
    r = v05_proton_accounting(two)  # 29 + 2 = 31 no, 29 + 3 = 32 yes (one peak), so the water peak alone
    assert r.status == RuleStatus.WARN
    assert [p["shift_ppm"] for p in r.evidence["tagged_peaks_needed"]] == [1.56]
    both = _tagged_case([10, 10, 5, 2], [(7.27, PeakRole.SOLVENT, 2.0), (1.56, PeakRole.WATER, 2.0)])
    r = v05_proton_accounting(both)  # 27 + 2 = 29, 27 + 4 = 31 no; needs more than the window: stays FAIL
    assert r.status == RuleStatus.FAIL
    both = _tagged_case([10, 10, 5, 3], [(7.27, PeakRole.SOLVENT, 2.0), (1.56, PeakRole.WATER, 2.0)])
    r = v05_proton_accounting(both)  # 28: one peak gives 30 (no), both give 32 (yes)
    assert r.status == RuleStatus.WARN and len(r.evidence["tagged_peaks_needed"]) == 2
    assert "7.27 ppm tagged solvent and the 1H peak at 1.56 ppm tagged water are analyte" in r.message or (
        "1.56 ppm tagged water" in r.message and "7.27 ppm tagged solvent" in r.message
    )


def test_v05_a_tagged_peak_does_not_change_a_count_that_already_fits():
    c = _tagged_case([10, 10, 8, 5], [(7.27, PeakRole.SOLVENT, 1.0)])
    r = v05_proton_accounting(c)  # 33 is inside [32, 35]
    assert r.status == RuleStatus.PASS and "tagged_peaks_needed" not in r.evidence


def test_v05_still_fails_when_no_subset_of_tagged_peaks_fits():
    c = _tagged_case([10, 10, 5, 3], [(7.27, PeakRole.SOLVENT, 1.0)])  # 28 or 29, window [32, 35]
    r = v05_proton_accounting(c)
    assert r.status == RuleStatus.FAIL and r.severity == "hard"
    assert "tagged_peaks_needed" not in r.evidence


def test_v05_hod_in_d2o_or_cd3od_never_rescues_a_wrong_count():
    for solvent in ("D2O", "CD3OD"):
        c = _tagged_case([10, 10, 6, 5], [(4.8, PeakRole.WATER, 3.0)], solvent=solvent)
        assert v05_proton_accounting(c).status == RuleStatus.FAIL, solvent
    # the same peak in a non-exchanging solvent does rescue it
    c = _tagged_case([10, 10, 6, 5], [(1.56, PeakRole.WATER, 3.0)])
    assert v05_proton_accounting(c).status == RuleStatus.WARN


def test_v05_a_residual_sized_tagged_peak_never_rescues_a_count():
    c = _tagged_case([10, 10, 6, 5, 1], [(7.27, PeakRole.SOLVENT, 0.4)], smiles=C20H34O)
    assert v05_proton_accounting(c).status == RuleStatus.PASS  # 32 fits without it
    c = _tagged_case([10, 10, 5, 3, 3], [(7.27, PeakRole.SOLVENT, 0.4)])
    assert v05_proton_accounting(c).status == RuleStatus.FAIL


def test_v05_tagged_peaks_on_another_integral_scale_do_not_rescue():
    c = _tagged_case([9.3, 9.3, 6.2, 6.2], [(7.27, PeakRole.SOLVENT, 3.0)])  # not proton counts
    assert v05_proton_accounting(c).status == RuleStatus.FAIL


def test_v05_tagged_rescue_still_reports_a_model_assignment_mismatch():
    c = _tagged_case([10, 10, 6, 5], [(7.27, PeakRole.SOLVENT, 3.0)])
    c.candidate.assignments = [PeakAssignment(peak_id=1, proton_count=3, environment="CH3")]
    r = v05_proton_accounting(c)
    assert r.status == RuleStatus.WARN
    assert r.evidence["assigned"] == 3 and "model assignments account for 3 H of 34" in r.message
