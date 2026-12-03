/** Call every one of `calls`, though some throw, then throw what they threw: one error as it is, several together. */
export function callEach(calls: Iterable<() => void>): void {
  const errors: unknown[] = [];
  for (const call of calls) {
    try {
      call();
    } catch (error) {
      errors.push(error);
    }
  }
  if (errors.length === 1) throw errors[0];
  if (errors.length > 1) throw new AggregateError(errors, "@drawcall/lod: several calls threw");
}
