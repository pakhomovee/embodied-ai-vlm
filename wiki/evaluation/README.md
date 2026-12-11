# Evaluation

| Task | Initial scene | Successful episode |
|---|---|---|
| Lift | Right arm, one red cube in the right-hand zone | Grasp the cube and lift it at least 5 cm above the tabletop. |
| Stack | Right arm, red and green cubes in the right-hand zone | Place the red cube centrally on the green cube and maintain a stable stack. |
| Sort | Both arms, red and green cubes in the shared middle zone | Place both cubes inside their respective outer target zones and keep them stable. |

**Open question for Sort.** Figure 6's final scene shows green on the left and red on the right. Its legend assigns red to the left zone and green to the right. The announcement says “corresponding target areas.” Confirm the intended mapping before scoring Sort.

Document which point on the cube is used for Lift height, the centering tolerance for Stack, the containment test for Sort, and the stability interval. Those choices affect reported success rates. The handout provides the physical outcomes, while the implementation must make the predicates reproducible. [Task diagrams, Figures 4–6](../../guidance/track1_details/track1_realworld_details.pdf)

Each task needs a Gym-style environment with repeatable seeded reset, a step function, and task-specific success detection. Record the coordinate frame, object and zone geometry, reset distribution, action interface, exact success predicate, maximum episode length, and evaluation seeds. Run multiple seeded episodes, report success rates per task, and retain representative successes and failures for the presentation and report.

The grading reference scores trajectory collection and deployable-policy evaluation separately. For each task, an environment earns 1 point, collection above 50% success earns 1, and a deployable policy above 50% in simulation earns 1 (20–50% earns 0.5). Simulated object poses can support collection and scoring. The evaluated policy receives only images, prompt, and proprioception. Real-robot evaluation adds up to 1 point per task for above 30% success (10–30% earns 0.5). The literature review and self-defined task/method account for 2 and 6 further points respectively, with up to 2 bonus points for approved custom-task deployment. [Project Announcement, §§4.2–4.4](../../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf)

The bundled recording exercises the adapter. Use a physics-based episode to measure whether actions achieve the task. [Available data](../data/README.md)

The intended real evaluation host has an i9-13900H, 32 GB RAM, and an RTX 4070 with 8 GB VRAM. The handout allows about 30 minutes for the team's on-site test. The December 30, 2026 presentation requires a robot or simulation video. The January 6, 2027 final submission calls for reproducible results, code, configurations, checkpoints, assets, and run instructions.
