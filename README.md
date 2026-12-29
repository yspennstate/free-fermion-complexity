# Exact complexity of free-fermion evolution

Yitzchak Shmalo

[Paper (PDF)](free-fermion-complexity.pdf), [LaTeX source](free-fermion-complexity.tex)

## Abstract

Nielsen measures the complexity of a unitary by its distance from the identity in a metric that makes many-body
directions expensive. Can interacting directions give a shorter way to a Gaussian fermion unitary than the free
ones? They never do if and only if every even product of w Majorana operators costs at least w/2, when quadratic
terms cost one. Then the distance, up to phase, is half the Euclidean length of the rotation angles, and the
complexity of every quadratic evolution is known at all times. With bounded penalties the straight path stops being
shortest after a time of order 1/n. We also find all conjugate points of the straight path, and for two and three
modes the exact time at which it stops being shortest. Preparing a Gaussian state is different: with polynomial
penalties, interacting paths are exponentially shorter. The proof bounds the distance from below by correlation
functions of one-body operators. The same bound gives exact distances for disjoint spin pairs and the exact
short-time slope for interacting Hamiltonians. Products of one-site unitaries have none either if operators on w
sites cost at least w.

## Code and data

`data.py` produces the data of every plot in the paper and writes it into `figs/`.

    pip install -r requirements.txt
    python data.py

It runs in a few minutes. To build the paper:

    pdflatex free-fermion-complexity.tex
    pdflatex free-fermion-complexity.tex

## Funding and declarations

Supported by the European Research Council (grant agreement No. 101041711), Convex Nexus Capital, the Israel
Science Foundation (grant 4101/25) and Axia through the BRAG Research Partnership. Google Cloud provided education
credits (credit 530550103). The author holds equity in Convex Nexus Capital and has a management role there.

The statements, proofs, computations, figures and text were produced by AI agents under the author's direction. The
paper's declaration says which system produced and checked what. No human referee has read the paper.
