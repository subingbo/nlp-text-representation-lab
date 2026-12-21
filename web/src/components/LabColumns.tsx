import type { ReactNode } from 'react'
import { useParams } from 'react-router-dom'
import { getChapter } from '../lib/chapters'

export function LabColumns({ notes, children }: { notes: ReactNode; children: ReactNode }) {
  const { chapter } = useParams<{ chapter: string }>()
  const meta = getChapter(chapter)
  return (
    <div className="lab-layout">
      <div className="lab-main">
        {meta && meta.howto.length > 0 && (
          <div className="operation-guide" role="note" aria-label="本页操作步骤">
            <span className="operation-label">怎么操作</span>
            <ol>
              {meta.howto.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ol>
          </div>
        )}
        {children}
      </div>
      <aside className="lab-aside">{notes}</aside>
    </div>
  )
}
