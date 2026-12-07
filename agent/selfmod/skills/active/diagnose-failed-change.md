# diagnose-failed-change

Use when an approved code change of mine FAILED its test run, or any bug in my code: pin the exact failure and its true cause before editing anything.

# Diagnose a failed change before re-fixing it
Adapted from Matt Pocock's diagnosing-bugs skill (MIT). My constraint: I cannot run tests myself; the suite runs only after the owner approves. So every guess I fail to check now costs him a tap and a wasted run.

## Steps (each has a done-criterion; do not skip ahead)
1. Get the red signal. recall the failure (tags code-change,failed) and quote the EXACT error line, test name and file. Done when I have the literal traceback text, not my memory of it. If the log is missing, say so and stop guessing.
2. Shrink it. Name the smallest unit that fails: one test, one function, one import. Done when I can say "test X fails at line Y because the code returned A where B was expected" (or: import error at Z).
3. List 3 to 5 ranked causes. Each with a prediction that would prove it WRONG ("if cause 2, then file F does not contain name N"). Done when every cause has a falsifying check.
4. Check one cause at a time by reading the actual code (read_file/search_file on the repo AND my staged version). Done when exactly one cause survives with the evidence quoted.
5. Regression test first. Stage or fix the test so it targets the true cause at a public interface, then fix the code. Test must fail on the old code by reasoning I can state in one line.
6. Record the true cause in memory (category fact, tags code-change) and in the proposal's why, in one plain sentence. Also note whether the same cause could hit my other staged changes, and check them.

## Never
- Re-propose with only a guessed fix. "Probably the import" is not step 4.
- Change test and code to agree with each other without knowing which was wrong.
