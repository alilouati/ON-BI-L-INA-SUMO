# ON-BI-L-INA-SUMO

An immune network traffic signal controller that keeps learning online, that is, while it controls traffic, under real-time constraints. It starts from a network designed offline by bi-level evolutionary optimisation (BI-L-INA) and adapts it during operation by:

- online reward/penalty learning of the idiotypic stimulation and suppression weights, with a forgetting factor;
- online clonal generation of new antibodies (clone, mutate, try, keep or remove), with a capped repertoire.

All experiments use SUMO (Eclipse SUMO 1.29, libsumo). Work in progress.
