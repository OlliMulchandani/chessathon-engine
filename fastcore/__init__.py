"""fastcore -- a from-scratch numba-JIT bitboard chess core.

Standalone alternative move-generation backend, kept entirely separate from
the shipped `agent.py` (which runs on python-chess). Nothing here is imported
by the submission until it has cleared the perft validation gate in
`perft_validate.py`.
"""
