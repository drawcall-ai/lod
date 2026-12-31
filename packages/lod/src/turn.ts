/** What runs last on each target, over its queue. */
const queues = new WeakMap<object, Promise<unknown>>();

/** Run `run` once everything queued on `target` before it has settled. */
export function inTurn<T>(target: object, run: () => Promise<T>): Promise<T> {
  const next = (queues.get(target) ?? Promise.resolve()).then(run);
  // The queue goes on past a failure; its caller has it.
  queues.set(
    target,
    next.catch(() => {}),
  );
  return next;
}
