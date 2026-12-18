export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function parseResponse(res: Response): Promise<any> {
  const text = await res.text()
  let data: any = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = null
  }
  if (!res.ok) {
    let detail = data?.detail
    if (Array.isArray(detail)) {
      detail = detail.map((d: any) => d.msg || JSON.stringify(d)).join('；')
    }
    if (!detail) detail = `请求失败（HTTP ${res.status}）`
    throw new ApiError(String(detail), res.status)
  }
  return data
}

export async function apiGet<T = any>(path: string): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, { headers: { Accept: 'application/json' } })
  } catch {
    throw new ApiError('无法连接到后端服务，请确认已启动 FastAPI（默认 http://127.0.0.1:8000）。', 0)
  }
  return parseResponse(res) as Promise<T>
}

export async function apiPost<T = any>(path: string, body: any = {}): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
    })
  } catch {
    throw new ApiError('无法连接到后端服务，请确认已启动 FastAPI（默认 http://127.0.0.1:8000）。', 0)
  }
  return parseResponse(res) as Promise<T>
}

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message
  return '发生了未知错误，请稍后再试'
}

export function formatInt(n: number | undefined | null): string {
  if (n === undefined || n === null || Number.isNaN(n)) return '—'
  return Math.round(n).toLocaleString('en-US')
}

export function format3(n: number | undefined | null, digits = 3): string {
  if (n === undefined || n === null || Number.isNaN(n)) return '—'
  return Number(n).toFixed(digits)
}
