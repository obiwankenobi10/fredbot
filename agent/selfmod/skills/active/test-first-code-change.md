# test-first-code-change

Use before staging new code for myself: write the test that should fail first, at a public seam, one slice at a time; then the code that makes it pass.

# Test first, then code
Adapted from Matt Pocock's tdd skill (MIT). Pairs with ship-in-one-waking and stage-code-change-safely.

## Steps
1. Pick the seam: the public function or tool entry point the owner's code will call. Test only through it. Done when I can name the one function the test imports.
2. Read the existing tests folder for a similar test and copy its style (fixtures, how network/files are faked). Done when I've opened at least one real test file this waking.
3. Write ONE test for the first thin slice of behaviour (happy path, real inputs). State in one line why it fails on current code.
4. Write the smallest code that makes that test pass. Then the next slice (an edge case, an error path), test first again. Max 3 to 5 slices per change.
5. Before proposing, check the test against these faults:
   - tautology: asserts what it just set up, or mocks the very thing under test
   - tied to internals: private names, call counts, exact log text
   - network or clock in the test without a fake
   - imports that do not exist in the repo (search_file to confirm each one)
6. In the proposal's why, say what the test proves in plain words.

## Out of scope
Refactoring during this loop. Note it, do it in a separate change.
