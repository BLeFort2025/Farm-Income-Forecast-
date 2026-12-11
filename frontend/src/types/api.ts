export type DollarBasis = 'nominal' | 'real';

export type NavTab =
  | 'overview'
  | 'forecast'
  | 'drivers'
  | 'commodities'
  | 'expenses'
  | 'farm-types'
  | 'geography'
  | 'balance-sheet'
  | 'farm-families'
  | 'guide';

export interface GeoOption {
  geo_code: string;
  geo_name: string;
  short_name: string;
  pr_uid: string;
  region: string;
}

export interface SectorProfile {
  id: string;
  label: string;
  short_label?: string;
  group: string;
  farm_type: string;
  cash_receipt_commodity: string | null;
  atdp_revenue_metric?: string;
  omafa_commodity: string;
  receipt_category: 'all' | 'Crops' | 'Livestock' | 'Direct Payments';
  is_sub_commodity: boolean;
  granularity_note: string | null;
}

export interface MetaResponse {
  geos: GeoOption[];
  sectors: SectorProfile[];
  years: {
    net_farm_income: [number, number];
    cash_receipts: [number, number];
    expenses: [number, number];
    value_added: [number, number];
    farm_types: [number, number];
    balance_sheet: [number, number];
    farm_families: [number, number];
    omafa_county: [number, number];
  };
  latest_year: number;
  cpi_base_year: number;
  latest_quarterly_receipts: string;
  latest_fppi: string;
  latest_fipi: string;
  manifest: Array<{
    source_id: string;
    provider: string;
    table_number: string;
    label: string;
    frequency: string;
    category: string;
    remote_release_time: string | null;
    cube_start_date: string | null;
    cube_end_date: string | null;
    row_count: number;
    synced_at: string;
  }>;
  web_sync_enabled?: boolean;
}

export interface UpdateCheckResponse {
  checked_at: string;
  total_sources: number;
  updates_count: number;
  up_to_date: boolean;
  web_sync_enabled?: boolean;
  updates_available: Array<{
    source_id: string;
    provider: string;
    table_number: string;
    label: string;
    local_end_date: string | null;
    remote_end_date: string | null;
    local_release_time: string | null;
    remote_release_time: string | null;
  }>;
  sources: Array<{
    source_id: string;
    provider: string;
    table_number: string;
    label: string;
    frequency: string;
    category: string;
    local_release_time: string | null;
    remote_release_time: string | null;
    local_end_date: string | null;
    remote_end_date: string | null;
    synced_at: string | null;
    row_count: number;
    needs_update: boolean;
  }>;
}
