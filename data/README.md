# Traces

`trace_seren.csv` and `trace_kalos.csv` are the job traces of the Acme
release (Hu et al., "Characterization of Large Language Model Development in
the Datacenter", NSDI '24), https://github.com/InternLM/AcmeTrace, licensed
CC-BY-4.0. They are not committed here; fetch them with:

```bash
git clone --depth 1 https://github.com/InternLM/AcmeTrace /tmp/AcmeTrace
cp /tmp/AcmeTrace/data/job_trace/trace_*.csv data/
```

`data/alibaba/openb_*.csv` are the `openb` GPU-sharing trace files from
https://github.com/alibaba/clusterdata (Alibaba GPU trace v2023, used by
Weng et al., "Beware of Fragmentation", ATC '23), included here for reproducibility;
they are not covered by this repository's MIT license. The upstream repository
states no license for them and asks users to cite the paper.
