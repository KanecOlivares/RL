"""Version-specific AquaCrop 3.1.2 access, including all private attributes."""
from importlib.metadata import version
import numpy as np
import pandas as pd
from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement
from aquacrop.solution.root_zone_water import root_zone_water


class AquaCropAdapter:
    def __init__(self, weather, start, days, crop_parameters, max_irrigation_mm):
        if version('aquacrop') != '3.1.2':
            raise RuntimeError('This adapter requires aquacrop==3.1.2')
        self.start = pd.Timestamp(start)
        self.day = 0
        # 3.1.2 recreates a fallow Crop by name without kwargs: 'custom' fails
        # because it lacks p_up1 etc. Use the generic Default scaffold, with
        # explicit lettuce overrides. Inherited parameters are documented.
        self.crop = Crop('Default', planting_date='11/01', **crop_parameters)
        self.model = AquaCropModel(
            self.start.strftime('%Y/%m/%d'),
            # Always initialize the full growing window: short same-year
            # horizons fail AquaCrop's cross-year planting-date calculation.
            # AquaCrop compares the end-of-step date to this boundary, so
            # start + 120 permits exactly 120 daily transitions.
            (self.start + pd.Timedelta(days=120)).strftime('%Y/%m/%d'),
            weather, Soil('ClayLoam'), self.crop, InitialWaterContent(value=['FC']),
            irrigation_management=IrrigationManagement(
                5, AppEff=100, MaxIrr=max_irrigation_mm,
                MaxIrrSeason=max_irrigation_mm * days))
        self.model._initialize()

    def state(self):
        cond, params = self.model._init_cond, self.model._param_struct
        crop = params.Seasonal_Crop_List[0]
        # Use AquaCrop's own calculation on the UPDATED profile. cond.depletion
        # and cond.taw are calculated earlier in the day by its irrigation routine.
        water = root_zone_water(params.Soil.Profile, cond.z_root, cond.th,
                                params.Soil.z_top, crop.Zmin, crop.Aer)
        depletion, taw = float(water[2]), float(water[4])  # both mm
        if taw <= 0:
            if self.day:
                raise RuntimeError('AquaCrop returned zero root-zone available water')
            fraction = 1.0  # reset is explicitly at field capacity
        else:
            fraction = float(np.clip(1 - depletion / taw, 0, 1))
        return dict(soil_water_fraction=fraction, root_zone_depletion_mm=depletion,
                    total_available_water_mm=taw, canopy_cover=float(cond.canopy_cover),
                    biomass_t_ha=float(cond.biomass) / 100,
                    root_depth_m=float(cond.z_root))

    def advance(self, irrigation_mm):
        self.model._param_struct.IrrMngt.depth = irrigation_mm
        self.model.run_model(num_steps=1, initialize_model=False)
        flux = self.model._outputs.water_flux
        row = flux.iloc[self.day] if isinstance(flux, pd.DataFrame) else flux[self.day]
        values = np.asarray(row)
        self.day += 1
        if int(values[0]) != self.day - 1 or int(values[2]) != self.day:
            raise RuntimeError('AquaCrop did not advance exactly one growing day')
        cond = self.model._init_cond
        natural = bool(cond.crop_mature or cond.crop_dead or cond.harvest_flag)
        reason = ('crop_dead' if cond.crop_dead else 'maturity' if cond.crop_mature
                  else 'harvest' if cond.harvest_flag else None)
        return self.state() | dict(actual_irrigation_mm=float(values[6]),
            drainage_mm=float(values[9]), natural_completion=natural,
            model_finished=bool(self.model._clock_struct.model_is_finished),
            termination_reason=reason)
