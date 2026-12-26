import type { Plugin } from 'vite';

/**
 * occt-wasm builds functions from text, which the Content-Security-Policy forbids. These replacements are what Emscripten writes
 * with DYNAMIC_EXECUTION=0.
 */
const REPLACED: readonly (readonly [from: string, to: string])[] = [
  [
    'return new Function(args1,invokerFnBody)',
    `return (humanName, throwBindingError, invoker, fn, runDestructors, fromRetWire, toClassParamWire, ...rest) => function (...args) {
      const destructors = needsDestructorStack ? [] : null;
      const wired = isClassMethodFunc ? [toClassParamWire(destructors, this)] : [];
      for (let i = 0; i < argCount; ++i) wired.push(rest[i](destructors, args[i]));
      const rv = invoker(fn, ...wired);
      if (needsDestructorStack) runDestructors(destructors);
      else {
        const first = isClassMethodFunc ? 1 : 2;
        let next = argCount;
        for (let i = first; i < argTypes.length; ++i) if (argTypes[i].destructorFunction !== null) rest[next++](wired[i - first]);
      }
      if (returns) return fromRetWire(rv);
    }`,
  ],
  [
    'var invokerFunction=new Function(Object.keys(captures),functionBody)(...Object.values(captures));',
    `var invokerFunction = (handle, methodName, destructorsRef, args) => {
      const values = argFromPtr.map((read, i) => read(args + i * GenericWireTypeSize));
      const called = kind === 3 ? undefined : Emval.toValue(handle);
      const value = kind === 0 ? called(...values) : kind === 2 ? new called(...values) : kind === 3 ? values.at(-1) : called[getStringOrSymbol(methodName)](...values);
      if (!retType.isVoid) return emval_returnValue(toReturnWire, destructorsRef, value);
    };`,
  ],
];

export function withoutEval(code: string): string {
  let result = code;
  for (const [from, to] of REPLACED) {
    if (result.split(from).length !== 2) throw new Error(`occt-wasm has changed: “${from}” is not there once`);
    result = result.replace(from, () => to);
  }
  if (/\bnew Function\b|\beval\(/.test(result)) throw new Error('occt-wasm has changed: it makes more functions from text');
  return result;
}

export const occtWithoutEval = (): Plugin => ({
  name: 'occt-without-eval',
  transform: { filter: { id: /occt-wasm\/dist\/occt-wasm\.js(\?|$)/ }, handler: (code) => ({ code: withoutEval(code), map: null }) },
});
