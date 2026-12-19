# ON-BI-L-INA-SUMO

An immune network traffic signal controller that keeps learning online, that is, while it controls traffic, under real-time constraints. It starts from a network designed offline by bi-level evolutionary optimisation (BI-L-INA) and adapts it during operation by:

- online reward/penalty learning of the idiotypic stimulation and suppression weights, with a forgetting factor and a state-conditioned reward;
- online clonal generation of new antibodies (clone, receptor editing, hypermutation, safe trials, maturation or removal), with protected memory cells and a capped repertoire;
- danger and damage signals (loss of throughput; all detectors of an approach silent) that decide when exploration is allowed, plus a calm gate that stops exploration in fluid traffic.

All experiments use SUMO (Eclipse SUMO 1.29, libsumo).

## Video abstract

[media/ON-BI-L-INA_video_abstract.mp4](media/ON-BI-L-INA_video_abstract.mp4) (101 s, real sumo-gui footage of the frozen and the online network under a detector failure).

## Layout

- `onbilina/online.py`: the online immune network controller (`OnlineINA`, `OnlineParams`).
- `onbilina/longscen.py`: the long continuous test streams (R-S1..R-S7, U1..U8, F1..F3, L1..L6).
- `onbilina/evaluate.py`, `onbilina/corridor.py`: single-intersection and corridor evaluation (resumable, CSV output).
- `onbilina/analyze_v2.py`: tables (mean delay, paired Wilcoxon tests, mean ranks, ablations, online activity).
- `results/paperC/`: all result CSVs (`eval*.csv`) and tables (`tables_v2.md`).

## Main result

Compared with the same network frozen, over 24 long scenarios and 30 seeds (replicated on 30 fresh seeds): equal delay in saturated and recurrent traffic; 10 to 65% less delay when all detectors of an approach fail; 7 to 9% more delay in evening traffic and under a single-lane detector fault.
