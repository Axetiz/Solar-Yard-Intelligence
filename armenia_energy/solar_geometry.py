"""Lightweight solar geometry for local preceding-hour weather profiles."""
from functools import lru_cache
from math import cos, exp, pi, radians, sin

MATH_YEAR = 365.2425


@lru_cache(maxsize=4096)
def sun_hours(day, latitude, longitude):
    lat = radians(latitude)
    for_hours = []
    doy = day.timetuple().tm_yday
    for hour in range(24):
        midpoint = hour + 0.5
        gamma = 2 * pi / MATH_YEAR * (doy - 1 + (midpoint - 12) / 24)
        eq = 229.18 * (.000075 + .001868*cos(gamma) - .032077*sin(gamma)
                       - .014615*cos(2*gamma) - .040849*sin(2*gamma))
        dec = (.006918 - .399912*cos(gamma) + .070257*sin(gamma) - .006758*cos(2*gamma)
               + .000907*sin(2*gamma) - .002697*cos(3*gamma) + .00148*sin(3*gamma))
        angle = radians((midpoint*60 + eq + 4*longitude - 240) / 4 - 180)
        up = sin(lat)*sin(dec) + cos(lat)*cos(dec)*cos(angle)
        east = -cos(dec)*sin(angle)
        north = cos(lat)*sin(dec) - sin(lat)*cos(dec)*cos(angle)
        dni = 1000 * exp(-.17 / max(.09, up)) if up > 0 else 0
        ghi = (dni + 110) * max(0, up)
        for_hours.append((up, east, north, dni, ghi))
    return tuple(for_hours)


def panel_sun(sun, dni, dhi, tilt, direction):
    """Direct beam, isotropic diffuse sky and 0.2 ground reflectance."""
    up, east, north, _, _ = sun
    if up <= 0:
        return 0.0
    slope, bearing = radians(tilt), radians(direction)
    incidence = up*cos(slope) + sin(slope)*(east*sin(bearing) + north*cos(bearing))
    sky_view = (1 + cos(slope))/2
    return dni * max(0, incidence) + dhi * sky_view + .2 * (dni*up + dhi) * (1-sky_view)
