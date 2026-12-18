import type { ReactNode } from 'react'

export function LabColumns({ notes, children }: { notes: ReactNode; children: ReactNode }) {
  return (
    <div className="lab-layout">
      <div className="lab-main">{children}</div>
      <aside className="lab-aside">{notes}</aside>
    </div>
  )
}
