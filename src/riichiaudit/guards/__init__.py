"""Tools that keep an analysis from fooling itself.

* ``freeze``: hashed records of what was fixed before the data were opened;
* ``receipts``: result files of long runs that refuse to be resumed with other settings or read with gaps;
* ``lineage``: which results rest on which programs and on which earlier results;
* ``retired``: a circuit breaker for functions found to be wrong;
* ``upstream``: a job starts only when the jobs it depends on have passed;
* ``blind_budget``: how many seeds a confirmation run needs, from blinded pilot summaries.
"""
