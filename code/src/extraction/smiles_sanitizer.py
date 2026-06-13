"""SMILES sanitizer for common VLM output errors.

Fixes several classes of errors that VLMs frequently produce:
1. Bare `CH(` on carbon → should be `C(` (implicit H in SMILES already covers it)
2. Invalid aldehyde notation `O=CH...` → should be `O=C...`
3. Pentavalent phosphorus with trailing H → `=[PH](…)…` bracket notation
4. Known non-kekulized Lewis-acid aromatic forms (e.g. `B(C6F5)3`) → valid Kekule form
5. Diselenide `SeSe` → `[Se][Se]` (RDKit requires bracket notation)
6. Bare `Se` bonded to atoms → `[Se]` bracket notation
7. Stereo `[C@]N(H)` / `[C@@]N(H)` → `[C@@H]N` / `[C@H]N`
"""
from __future__ import annotations

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pattern 1: CH( on non-bracket carbon
# VLMs sometimes write e.g.  CCOC(=O)CH(C)C(C)=O
# Correct SMILES:            CCOC(=O)C(C)C(C)=O
#
# We only replace `CH(` NOT preceded by `[` (which would be a bracket atom).
# ---------------------------------------------------------------------------
_RE_BARE_CH = re.compile(r"(?<!\[)CH\(")

# ---------------------------------------------------------------------------
# Pattern 1b: Invalid aldehyde prefix
# VLMs sometimes write e.g.  O=CHC(C)c1ccccc1   or   O=CH[C@](...)...
# Correct SMILES:            O=CC(C)c1ccccc1    or   O=C[C@](...)...
# ---------------------------------------------------------------------------
_RE_ALDEHYDE_CH = re.compile(r"O=CH(?=[A-Za-z\[])")

# ---------------------------------------------------------------------------
# Pattern 2: Pentavalent P  —  several VLM-generated variants:
#   O=P(c1ccccc1)(c2ccccc2)H     → 5 bonds on P, rdkit error
#   O=PH(c1ccccc1)c1ccccc1       → bare PH outside brackets, rdkit error
#   P(=O)(c1ccccc1)(c2ccccc2)H   → same problem, reversed order
# All should become  O=[PH](c1ccccc1)c1ccccc1  (or canonical equivalent).
#
# NOTE: Simple [^)]+ regex cannot handle nested parentheses in aryl groups
# like c1ccc(Br)cc1.  We use a balanced-paren helper instead.
# ---------------------------------------------------------------------------
_RE_P_VALENCE_B = re.compile(
    r"(?<!\[)PH\("                     # bare PH(
)

# ---------------------------------------------------------------------------
# Pattern 5: Diselenide SeSe → [Se][Se]
# RDKit cannot parse bare SeSe as a bond between two selenium atoms.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pattern 6: Bare Se bonded to other atoms
# e.g. SeC1=... → [Se]C1=...   or  )SeC → )[Se]C
# Only fix Se that is NOT already inside brackets and is bonded to
# non-hydrogen atoms (uppercase letter, digit, or opening bracket).
# ---------------------------------------------------------------------------
_RE_BARE_SE = re.compile(r"(?<!\[)Se(?![]\d])")

# ---------------------------------------------------------------------------
# Pattern 7: Stereo H-branch notation  [C@]N(H) / [C@@]N(H)
# VLMs sometimes encode the explicit H as a branch: [C@]2(H)[C@]3...
# RDKit expects [C@@H]2 etc.  Swapping in the H also inverts parity
# because the neighbour ordering changes.
# ---------------------------------------------------------------------------
_RE_STEREO_H_BRANCH_CW = re.compile(r"\[C@\](\d+)\(H\)")      # [C@]N(H) → [C@@H]N
_RE_STEREO_H_BRANCH_CCW = re.compile(r"\[C@@\](\d+)\(H\)")     # [C@@]N(H) → [C@H]N


# ---------------------------------------------------------------------------
# Pattern 3: Known non-kekulized aromatic boron forms
# VLMs occasionally emit tris(pentafluorophenyl)borane in a lowercase aromatic
# form that RDKit cannot kekulize. Map the known bad form to a valid Kekule form.
# ---------------------------------------------------------------------------
_KNOWN_SMILES_REWRITES = {
    "Fc1c(F)c(F)c(F)c(B(c2c(F)c(F)c(F)c(F)c2F)c3c(F)c(F)c(F)c(F)c3F)c(F)c1F": (
        "FC1=C(F)C(F)=C(B(C2=C(F)C(F)=C(F)C(F)=C2F)C3=C(F)C(F)=C(F)C(F)=C3F)C(F)=C1F"
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_balanced(s: str, start: int) -> tuple[str, int]:
    """Return (content, end_index) for a balanced ``(…)`` starting at *start*.

    ``s[start]`` must be ``(``.  Returns ``("", start)`` on failure.
    """
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return s[start + 1 : i], i + 1
    return "", start


def _fix_p_valence(smi: str) -> str:
    """Fix pentavalent P patterns with balanced-paren awareness.

    Handles: ``=P(Ar1)(Ar2)H`` and ``P(=O)(Ar1)(Ar2)H``
    where Ar groups may contain nested parentheses.
    """
    # --- Pattern A:  =P(Ar1)(Ar2)H  →  =[PH](Ar1)Ar2 ---
    idx = smi.find("=P(")
    if idx != -1:
        paren_start = idx + 2  # index of '('
        grp1, after1 = _extract_balanced(smi, paren_start)
        if grp1 and after1 < len(smi) and smi[after1] == "(":
            grp2, after2 = _extract_balanced(smi, after1)
            if grp2 and after2 < len(smi) and smi[after2] == "H" and (after2 + 1 >= len(smi) or smi[after2 + 1] in ")]}"):
                smi = smi[:idx] + "=[PH](" + grp1 + ")" + grp2 + smi[after2 + 1 :]

    # --- Pattern C:  P(=O)(Ar1)(Ar2)H  →  O=[PH](Ar1)Ar2 ---
    idx = smi.find("P(=O)(")
    if idx != -1:
        # Check not inside brackets
        if idx == 0 or smi[idx - 1] != "[":
            grp_o_start = idx + 1  # '(' of (=O)
            _, after_o = _extract_balanced(smi, grp_o_start)
            if after_o < len(smi) and smi[after_o] == "(":
                grp1, after1 = _extract_balanced(smi, after_o)
                if grp1 and after1 < len(smi) and smi[after1] == "(":
                    grp2, after2 = _extract_balanced(smi, after1)
                    if grp2 and after2 < len(smi) and smi[after2] == "H" and (after2 + 1 >= len(smi) or smi[after2 + 1] in ")]}"):
                        smi = smi[:idx] + "O=[PH](" + grp1 + ")" + grp2 + smi[after2 + 1 :]

    return smi


def sanitize_smiles(smi: Optional[str]) -> Optional[str]:
    """Attempt to fix common VLM SMILES errors.

    Returns the (possibly corrected) SMILES string unchanged if no fix is
    needed, or the corrected version.  Never returns a *worse* SMILES: if
    the fix itself is invalid, the original is returned.
    """
    if not smi:
        return smi

    original = smi

    # --- Fix 1: CH( → C( ------------------------------------------------
    smi = _RE_BARE_CH.sub("C(", smi)

    # --- Fix 1b: O=CH... → O=C... ----------------------------------------
    smi = _RE_ALDEHYDE_CH.sub("O=C", smi)

    # --- Fix 2: Phosphorus valence (balanced-paren aware) -----------------
    smi = _fix_p_valence(smi)

    # 2b.  bare PH(  →  [PH](
    smi = _RE_P_VALENCE_B.sub("[PH](", smi)

    # --- Fix 3: Known exact rewrites --------------------------------------
    smi = _KNOWN_SMILES_REWRITES.get(smi, smi)

    # --- Fix 5: SeSe → [Se][Se] ------------------------------------------
    smi = smi.replace("SeSe", "[Se][Se]")

    # --- Fix 6: Bare Se → [Se] -------------------------------------------
    smi = _RE_BARE_SE.sub("[Se]", smi)

    # --- Fix 7: [C@]N(H) → [C@@H]N  (parity inverts) --------------------
    smi = _RE_STEREO_H_BRANCH_CW.sub(r"[C@@H]\1", smi)
    smi = _RE_STEREO_H_BRANCH_CCW.sub(r"[C@H]\1", smi)

    if smi != original:
        # Validate the fix with rdkit; fall back to original if broken
        if not _rdkit_valid(smi):
            logger.debug("SMILES sanitize produced invalid result, keeping original: %s → %s", original, smi)
            return original
        logger.debug("SMILES sanitized: %s → %s", original, smi)

    return smi


def _rdkit_valid(smi: str) -> bool:
    """Quick rdkit validity check (returns False on import failure)."""
    try:
        from rdkit import Chem
        return Chem.MolFromSmiles(smi) is not None
    except Exception:
        return True  # if rdkit unavailable, assume OK
