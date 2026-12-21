// 单一主色 + 中性色 + 极少量强调色；全部为纯色，不用渐变。
export const COLORS = {
  paper: '#ffffff',
  surface: '#FFFFFF',
  surfaceSoft: '#f8f9fb',
  tone: '#f0f3f9',
  toneStrong: '#e2e9f4',
  ink: '#202124',
  inkSoft: '#51545c',
  muted: '#70737c',
  line: '#edeef2',
  lineStrong: '#dfe0e5',
  teal: '#2565d8',
  tealDeep: '#1c57b9',
  tealSoft: '#eaf2ff',
  tealMid: '#83acfb',
  amber: '#B5792A',
  amberDeep: '#79521A',
  amberSoft: '#F5EAD8',
  slate: '#818693',
  slateSoft: '#f0f0f3',
  rose: '#A64B45',
  roseSoft: '#F7E9E7',
}

export const FONT_BODY =
  '"Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", sans-serif'
export const FONT_NUM = '"Cascadia Code", "SFMono-Regular", Consolas, "Liberation Mono", monospace'

export const tooltipBase = {
  backgroundColor: 'rgba(32, 33, 36, 0.96)',
  borderWidth: 0,
  padding: [9, 12],
  textStyle: { color: '#F6F8F5', fontSize: 12.5, fontFamily: FONT_BODY },
  extraCssText: 'border-radius: 9px; max-width: 340px; white-space: normal; line-height: 1.6;',
}

export const axisBase = {
  axisLine: { lineStyle: { color: COLORS.lineStrong } },
  axisTick: { show: false },
  axisLabel: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_NUM },
  splitLine: { lineStyle: { color: COLORS.line, type: 'dashed' as const } },
  nameTextStyle: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_BODY },
}

export const chartFont = FONT_BODY
