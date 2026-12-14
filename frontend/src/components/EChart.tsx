import React, { useEffect, useRef } from 'react';
import { echarts, EChartsCoreOption } from '../utils/echartsSetup';

interface EChartProps {
  option: EChartsCoreOption;
  height?: number | string;
  className?: string;
  onChartClick?: (params: any) => void;
}

export const EChart: React.FC<EChartProps> = ({
  option,
  height = 360,
  className = '',
  onChartClick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: 'svg' });
    instanceRef.current = chart;

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.dispose();
      instanceRef.current = null;
    };
  }, []);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    chart.setOption(option, { notMerge: true, lazyUpdate: true });
  }, [option]);

  useEffect(() => {
    const chart = instanceRef.current;
    if (!chart) return;
    chart.off('click');
    if (onChartClick) {
      chart.on('click', onChartClick);
    }
  }, [onChartClick]);

  return (
    <div
      ref={containerRef}
      style={{ height: typeof height === 'number' ? `${height}px` : height, width: '100%' }}
      className={className}
    />
  );
};
