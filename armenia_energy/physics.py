"""Power equations shared by the notebook and the hosted calculator."""


def solar_ac_before_clipping(irradiance, air_temp, dc_kwp, losses, noct, coefficient):
    """AC power in kW from hourly plane-of-array radiation in W/m²."""
    cell_temp = air_temp + irradiance * (noct - 20) / 800
    return dc_kwp * irradiance / 1000 * (1 + coefficient * (cell_temp - 25)) * (1 - losses)


def hydro_available_kw(turbine_flow, head, efficiency):
    """Power in kW for turbine flow in m³/s and head in metres."""
    return 9.80665 * turbine_flow * head * efficiency
