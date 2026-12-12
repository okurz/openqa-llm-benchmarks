# Recent-jobs ticket crosscheck: Qwen4 GSQ-RCO against Qwen4 UD-Q4_K_M

Plan 030, ticket poo#210528, 2026-12-11. Two models investigate the same recent o3 failures; each
comment is read against the Progress ticket that describes the failure, so no operator time is spent
picking winners.

## Sample

Every Progress ticket updated since 2026-10-12 that names openQA job URLs: 9 tickets, 19 jobs, 18
with a served `autoinst-log.txt`. Run `/tmp/v3/recent19.json`: both arms answered all 19 jobs with
zero errors; candidate median 45.3 s / p90 111.5 s, control 54.2 s / 83.0 s.

Verdict per job and arm: **match** names the same failing module and the same cause the ticket
names; **partial** names the right module or symptom but not the ticket's cause; **contradiction**
names a cause that points elsewhere; **neutral** no failure to adjudicate (the job passed).

| Job | Ticket | Ticket says | Candidate | Control |
|---|---|---|---|---|
| 6277861 | #208764 | indicator overlap after fontawesome 7 | neutral (passed) | neutral (passed) |
| 6277870 | #208764 | same | partial, Test issue | partial, Test issue |
| 6277886 | #208764 | same | partial, Test issue | partial, Test issue |
| 6304451 | #209598 | noisy stacktrace; SUT shows `/dev/mapper/root` inactive | match, Product bug | match, Product bug |
| 6320209 | #209829 | worker uploaded `bootloader` before the structure existed | partial, Test issue | partial, Test issue |
| 6323674 | #209919 | `shutdown` hung 300 s, sporadic <1 % | neutral (passed) | neutral (passed) |
| 6323697 | #209919 | same | partial, Product bug | partial, Product bug |
| 6332831 | #210087 | Minion asset download / cache restart | match, Infrastructure | match, Infrastructure |
| 6332843 | #210087 | same | match, Infrastructure | match, Infrastructure |
| 6333015 | #210087 | same | match, Infrastructure | match, Infrastructure |
| 6333071 | #210087 | same | match, Infrastructure | match, Infrastructure |
| 6333233 | #210087 | same | neutral (passed) | neutral (passed) |
| 6337581 | #209814 | Perl warnings in the log (noise ticket) | partial, Infrastructure | partial, Infrastructure |
| 6352395 | #210654 | command server could not bind port 20043 | partial, Infrastructure | partial, Infrastructure |
| 6365780 | #211053 | `/uploadlog` read race | neutral (passed) | neutral (passed) |
| 6366224 | #211053 | same | match, Test issue | match, Test issue |
| 6367118 | #211053 | same | match, Test issue | match, Test issue |
| 6367646 | #211053 | same | neutral (passed), Infrastructure | neutral (passed), Test issue |
| 6398725 | #211620 | unexpected `devel:openQA` downgrade in zypper | partial, Infrastructure | partial, Infrastructure |

## Counts

14 jobs had a failure to adjudicate; 5 passed and count as neutral for both arms.

| Arm | match | partial | contradiction |
|---|---|---|---|
| candidate | 6 | 8 | 0 |
| control | 6 | 8 | 0 |

The arms agree on the verdict of every single job: no case where one explained the failure and the
other did not, and no comment that names a cause the ticket rules out. They also agree on the
proximate failure in all 14: same module or same setup phase, same failing command or needle.

Differences are depth, not direction. The control arm adds an observation the candidate drops in
three places: the cache at 994 of 1000 GiB (job 6332831), earlier asset downloads completing before
the stalled one (6333071), and the neighbouring runs' status (6277870). The candidate is tighter and
sometimes omits that context. One class oddity: the candidate labels the passed job 6367646
`Infrastructure problem` while the control labels it `Test issue`; neither should classify a passed
job at all.

## Class against the ticket

Class is compared, never gated. Where the ticket names an infrastructure cause (#210087, #210654) the
arms say Infrastructure; where it names a test-side race or needle (#211053, #208764) they say Test
issue. They diverge where the ticket is about log or tooling quality rather than a failure cause:
#209598 is filed about a noisy stacktrace and both arms answer `Product bug` for the inactive
`/dev/mapper/root`; #209919 is filed as sporadic and both answer `Product bug`; #209829 is filed
against openQA's module-upload ordering and both answer `Test issue`.

So the class is right when the ticket states a cause of the kind the tool models (test, product,
infrastructure) and wrong when the ticket describes a defect in the tooling that produced the log.
That is the same ceiling plan 025 found: the label, not the model, is the weak part.

## The one place a reader would be misled

Job 6352395: the ticket's cause is a command server that could not bind port 20043. Both arms stop
one level above it — "isotovideo lost the API connection, `no test modules scheduled/uploaded`" —
which is the symptom the log shows. A reader following either comment looks at the network, not at
the port conflict. Neither model digs below the first coherent explanation when the log only carries
the symptom, and that is a property of the input, not of the weights: the log line with
`Can't create listen socket: Address already in use` is not in this job's log excerpt.

## Decision

The two models are interchangeable on this sample: 6 matches, 8 partials, no contradictions, no
case that separates them, and the same proximate attribution in every job. This confirms plan 029's
"not separable" and adds the reason: what limits comment quality here is the reference and the log
excerpt, not the model. `UD-Q4_K_M` stays the o3 backend; GSQ-RCO keeps its role on w38 for coding,
where its speed is the point.

What would make comment quality a real gate: a labelled cause per job (this 9-ticket set is the
start of one), and a tool change that shows the investigation the lines above the first symptom.
Neither is a model choice, so no further candidate should be measured against this instrument until
the reference exists.
