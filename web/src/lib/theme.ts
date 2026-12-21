// 单一主色 + 中性色 + 极少量强调色；全部为纯色，不用渐变。
export const COLORS = {
  paper: '#F2F4F0',
  surface: '#FFFFFF',
  surfaceSoft: '#F5F7F4',
  tone: '#EDF1EC',
  toneStrong: '#E3EAE4',
  ink: '#18231E',
  inkSoft: '#46544D',
  muted: '#6E7C74',
  line: '#E2E7E1',
  lineStrong: '#CDD7D0',
  teal: '#0D6B5F',
  tealDeep: '#084F46',
  tealSoft: '#DDECE8',
  tealMid: '#7FB8AE',
  amber: '#B5792A',
  amberDeep: '#79521A',
  amberSoft: '#F5EAD8',
  slate: '#7C8982',
  slateSoft: '#E9EEEA',
  rose: '#A64B45',
  roseSoft: '#F7E9E7',
}

export const FONT_BODY =
  '"Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", sans-serif'
export const FONT_NUM = '"Cascadia Code", "SFMono-Regular", Consolas, "Liberation Mono", monospace'

export const tooltipBase = {
  backgroundColor: 'rgba(24, 35, 30, 0.96)',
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
