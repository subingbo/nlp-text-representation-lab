import type { ReactNode } from 'react'
import { useChapterProgress } from '../hooks'
import { getChapter } from '../lib/chapters'
import { useTool, Workspace } from './Workspace'
import { Check, ChevronDown } from 'lucide-react'
import { titles } from './Navigation'

export function LabColumns({
  notes,
  children,
  controls,
  reset,
}: {
  notes: ReactNode
  children: ReactNode
  controls?: ReactNode
  reset?: () => void
}) {
  const { path } = useTool()
  const chapter = path.slice(6)
  const meta = getChapter(chapter)
  const { done, toggle } = useChapterProgress()
  const guide = (
    <div className="legacy guidance">
      <details>
        <summary>
          操作说明
          <ChevronDown size={16} />
        </summary>
        <ol>
          {meta?.howto.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      </details>
      {notes}
      <button className="flat" aria-pressed={done.includes(chapter)} onClick={() => toggle(chapter)}>
        {done.includes(chapter) && <Check size={15} />}
        {done.includes(chapter) ? '已完成 · 点击取消' : '标记为已完成'}
      </button>
    </div>
  )
  const body = <div className="legacy lab-main">{children}</div>
  if (chapter === 'cbow')
    return (
      <>
        {body}
        {guide}
      </>
    )
  return (
    <Workspace
      settings={
        <>
          {controls}
          {guide}
        </>
      }
      reset={reset}
    >
      <h1>{titles[path]}</h1>
      {body}
    </Workspace>
  )
}
