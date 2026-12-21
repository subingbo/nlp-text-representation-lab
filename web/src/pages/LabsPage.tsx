import { PreprocessLab } from './labs/PreprocessLab'
import { WindowLab } from './labs/WindowLab'
import { LsaLab } from './labs/LsaLab'
import { AccelLab } from './labs/AccelLab'
import { BertLab } from './labs/BertLab'

const labs: Record<string, () => JSX.Element> = {
  preprocess: PreprocessLab,
  window: WindowLab,
  lsa: LsaLab,
  accel: AccelLab,
  bert: BertLab,
}

export default function LabsPage({ chapter }: { chapter: string }) {
  const Lab = labs[chapter]
  return <Lab />
}
