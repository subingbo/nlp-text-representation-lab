import { createContext, useContext, useCallback, useEffect, useState } from 'react'

export function usePersistentState<T>(key: string, initial: T): [T, React.Dispatch<React.SetStateAction<T>>] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = window.localStorage.getItem(key)
      if (raw === null) return initial
      return JSON.parse(raw) as T
    } catch {
      return initial
    }
  })
  useEffect(() => {
    try {
      window.localStorage.setItem(key, JSON.stringify(value))
    } catch {
      /* 浏览器禁用了本地存储时忽略即可 */
    }
  }, [key, value])
  return [value, setValue]
}

export const PROGRESS_KEY = 'cijian_progress_v1'

export function useProgressState() {
  const [done, setDone] = usePersistentState<string[]>(PROGRESS_KEY, [])
  const toggle = useCallback(
    (id: string) => {
      setDone((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
    },
    [setDone],
  )
  return { done, toggle }
}

export const ProgressContext = createContext<ReturnType<typeof useProgressState> | null>(null)
export function useChapterProgress() {
  const value = useContext(ProgressContext)
  if (!value) throw new Error('Missing ProgressContext')
  return value
}

export function useDebouncedValue<T>(value: T, delay = 220): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const t = window.setTimeout(() => setDebounced(value), delay)
    return () => window.clearTimeout(t)
  }, [value, delay])
  return debounced
}
