export const COLORS = {
  paper: '#F3F5EF',
  surface: '#FFFFFF',
  surfaceSoft: '#F8F9F5',
  ink: '#17231F',
  inkSoft: '#43524C',
  muted: '#748078',
  line: '#DDE1D9',
  lineStrong: '#C8CEC5',
  teal: '#0E6F64',
  tealDeep: '#0A544C',
  tealSoft: '#E3F0EC',
  amber: '#BF7A1F',
  amberSoft: '#FAEEDB',
  rose: '#B84A5E',
  roseSoft: '#F8E5E8',
  slate: '#6B7A90',
  slateSoft: '#EDF0F4',
  sand: '#E2C28E',
  pineLight: '#7FB3AA',
}

export const FONT_BODY =
  '"Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Hiragino Sans GB", sans-serif'
export const FONT_NUM = '"Cascadia Code", "SFMono-Regular", Consolas, "Liberation Mono", monospace'

export const tooltipBase = {
  backgroundColor: 'rgba(23, 35, 31, 0.94)',
  borderWidth: 0,
  padding: [9, 12],
  textStyle: { color: '#F7F8F4', fontSize: 12.5, fontFamily: FONT_BODY },
  extraCssText: 'border-radius: 9px; box-shadow: 0 8px 24px rgba(15, 28, 23, 0.18); max-width: 340px; white-space: normal; line-height: 1.6;',
}

export const axisBase = {
  axisLine: { lineStyle: { color: COLORS.lineStrong } },
  axisTick: { show: false },
  axisLabel: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_NUM },
  splitLine: { lineStyle: { color: '#E9ECE5', type: 'dashed' as const } },
  nameTextStyle: { color: COLORS.muted, fontSize: 11.5, fontFamily: FONT_BODY },
}

export const chartFont = FONT_BODY
