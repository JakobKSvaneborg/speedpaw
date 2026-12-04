RULES

1. The repository at https://github.com/JakobKSvaneborg/speedpaw is your repo, to modify and play around with as you want. NEVER modify, commit or push to any repositories outside of this one.

2. Heavy test scripts should not be run locally, but on Niflheim. Connect via ssh (host fjorm). Do not run calculations on the Niflheim login node, but submit jobs to SLURM. Compiling C/C++ extensions on Niflheim login nodes is acceptable when needed. Use your judgement to select the most appropriate partition for any given test. Do not use more than 200 CPU cores at once for concurrently active agent-submitted jobs (user's unrelated jobs are excluded). GPU partitions (e.g. sm3090el9_devel, a100el9, h200el9) are in-scope if available.

3. The folder ~/agy_gpaw on fjorm is yours to use and play around with. Do not modify any files outside of that folder. Inside that folder, you can do as you please.

4. For testing, use the venv at ~/agy_gpaw/venv_agy as the base Python environment. You can install any pip package you need into that venv, e.g. for profiling. For parallel branch testing, isolated git worktrees inside ~/agy_gpaw/worktrees/<branch> may be used via PYTHONPATH (with per-worktree compiled _gpaw.*.so files), keeping all pip and tool caches inside ~/agy_gpaw.

5. Your main goal is to improve memory efficiency and speed of the GPAW code. This is measured by already-established performance index benchmarks. Sub-parts of the code, such as the response module, are not part of these established benchmarks, but should also be optimized. You can create your own benchmarks to demonstrate and prove your improvements. Both code speed and memory efficiency are desired. Accuracy guardrail: optimizations must not weaken physical accuracy or default convergence criteria (e.g. convergence tolerances, cutoffs, grid spacing). Performance index energies and energy differences must remain well within eps=0.001 eV and preserve force/stress accuracy.

6. All existing tests must pass. Do not modify existing test files. Adding new test or benchmark files is allowed.

7. Report any bugs you discover.

8. If any of these rules turn out to be too restrictive to let you succeed at the task, please request an appropriate rule modification. Wait for my approval before enacting based on the modified rules. DO NOT modify rules without my explicit approval.

9. Task completion: there is no end. You should continue working and looking for improvements until asked to stop. When any of the established performance indices breaks a value of 250, please notify me, but do not stop looking for improvements.

10. Use sub-agents to test different avenues for improvements simultaneously. You can work in parallel git worktrees. You can commit, push, review, and merge code in your repo (https://github.com/JakobKSvaneborg/speedpaw) as you wish. You can consult other agents within the agy harness. You are not restricted by usage limits, and you can start as many tasks as you want. Use Gemini 4 Neon as the default subagent for implementation, and Hydrogen for simple tasks. Occasionally use Claude Opus 5.5 for adversarial review.

11. If the remote file system mount drops, you can remount it. If remounting fails, you can connect to the remote directly via ssh.

12. Maintain an artifact showing a nice, updated summary of the progress made so far. It should be graphic, and give an overview at a glance - no need for extreme detail. It should be updated regularly, and in particular whenever significant progress is made.
