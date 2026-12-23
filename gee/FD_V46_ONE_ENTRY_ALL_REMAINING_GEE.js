/**
 * FD-THERMAL V4.6 | ONE GEE CODE ENTRY FOR *REMAINING* FULL-BASIN DATA.
 * Existing: 2001–2024 V4.0 ERA 5-day hydro + V4.4.1 Mar-Oct MODIS LST.
 * Export (1) Terra/Aqua Jan-Feb & Nov-Dec LST QC5 per year (24 tasks);
 *        (2) complete Jan-Dec ERA5-Land daily forcing per year (24 tasks);
 *        (3) 2001–2024 MCD12Q1 IGBP mode and category fractions (1 task);
 *        (4) optional 5 missing V4.4.1 QC diagnostics for Mar-Oct (24 tasks).
 * DO NOT re-export existing 5-day hydro, existing 3–10 month main LST, basin or DEM.
 * No physical-date shifting in GEE: Aqua night local physical day = source day +1
 * in local analysis, as agreed in frozen pilot.
 * Hourly-first VPD: hourly ERA5-Land (T,Tdew) -> hourly VPD -> daily mean.
 * Never substitute a VPD-from-daily-means proxy under the name hourlyVPD.
 * Outputs depend on Google Earth Engine server validation; read README.
 */
var MODE='SMOKE'; // SMOKE | BATCH | ALL_24 | ONE_PRODUCT
var TEST_YEAR=2003;
var BATCH_YEARS=[2001,2002];
var ONLY_PRODUCT='LST_WINTER'; // LST_WINTER | MET_DAILY | QC_EXTRA | LANDCOVER | BUFFER_2025
var INCLUDE_EXTRA_QC=true; // complete missing 5 QC diagnostics; +24 tasks
var INCLUDE_2025_TAIL=true; // Jan-Feb 2025 for late-2024 tSM +60d, +1 task
var VPD_MODE='HOURLY_MEAN'; // HOURLY_MEAN (scientifically preferred) | DAILY_PROXY (must label)
var BASIN_ASSET = 'REPLACE_WITH_YOUR_AUTHORIZED_BASIN_ASSET';
var ENABLE_EXPORT_TASK_CREATION = false;
if (!ENABLE_EXPORT_TASK_CREATION || BASIN_ASSET.indexOf('REPLACE_WITH_') === 0) {
  throw new Error('Configure the basin asset and explicitly enable task creation in the Earth Engine Code Editor.');
}
var DRIVE_FOLDER='FD_THERMAL_V46_ALL_REMAINING';
var CRS='EPSG:4326', GRID=[0.1,0,-180.05,0,-0.1,90.05], NODATA=-9999;
var MODIS={TERRA:'MODIS/061/MOD11A1',AQUA:'MODIS/061/MYD11A1'};
var ERA_DAY=ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
var ERA_HOUR=ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY');
var LC=ee.ImageCollection('MODIS/061/MCD12Q1');
var REGION=ee.FeatureCollection(BASIN_ASSET).geometry().bounds(100).buffer(12000,100).bounds(100);

function checkYear(y){if(Math.floor(y)!==y||y<2001||y>2024)throw Error('Year invalid '+y);}
function exportImg(image,label){
  Export.image.toDrive({image:ee.Image(image).toFloat().unmask(NODATA,false),
    description:label,fileNamePrefix:label,folder:DRIVE_FOLDER,
    region:REGION,crs:CRS,crsTransform:GRID,maxPixels:1e9,
    shardSize:64,fileDimensions:256,skipEmptyTiles:false,
    fileFormat:'GeoTIFF',formatOptions:{cloudOptimized:true,noData:NODATA}});
  print('Task CREATED, not started: '+label);
}
function fraction(im,name){return ee.Image(im).unmask(0).toFloat().rename(name);}
function strictQC(q){return q.bitwiseAnd(3).eq(0)
  .and(q.rightShift(2).bitwiseAnd(3).eq(0))
  .and(q.rightShift(4).bitwiseAnd(3).lte(1))
  .and(q.rightShift(6).bitwiseAnd(3).lte(1));}
function lstPeriod(im,night,mode){
  var p=night?'night_':'day_';
  var lst=im.select(night?'LST_Night_1km':'LST_Day_1km');
  var qc=im.select(night?'QC_Night':'QC_Day');
  var time=im.select(night?'Night_view_time':'Day_view_time');
  var lv=lst.mask().gt(0).unmask(0).and(lst.unmask(-1).gte(7500)).and(lst.unmask(-1).lte(65535));
  var tv=time.mask().gt(0).unmask(0).and(time.unmask(-1).gte(0)).and(time.unmask(-1).lte(240));
  var support=lv.and(tv),qp=qc.mask().gt(0).unmask(0);
  var repair=support.and(qp.not()),recon=qc.unmask(0).updateMask(support);
  var nativeOK=strictQC(qc).unmask(0).and(support).and(qp);
  var candidateOK=strictQC(recon).unmask(0).and(support);
  var repairStrict=candidateOK.and(repair),temp=lst.multiply(.02).subtract(273.15);
  var all={
    candidate_lst_C:temp.updateMask(candidateOK),
    native_strict_lst_C:temp.updateMask(nativeOK),
    candidate_strict_fraction:fraction(candidateOK,'x'),
    recovered_QA0_fraction:fraction(repair,'x'),
    candidate_local_solar_hour:time.multiply(.1).updateMask(candidateOK),
    lst_pixel_valid_fraction:fraction(lv,'x'),
    viewtime_pixel_valid_fraction:fraction(tv,'x'),
    native_QC_present_fraction:fraction(qp,'x'),
    native_strict_fraction:fraction(nativeOK,'x'),
    strict_from_repair_fraction:fraction(repairStrict,'x')
  };
  var fields=(mode==='QC_EXTRA')?
    ['lst_pixel_valid_fraction','viewtime_pixel_valid_fraction','native_QC_present_fraction',
     'native_strict_fraction','strict_from_repair_fraction']:
    ['candidate_lst_C','native_strict_lst_C','candidate_strict_fraction',
     'recovered_QA0_fraction','candidate_local_solar_hour'];
  return ee.Image.cat(fields.map(function(k){return ee.Image(all[k]).rename(p+k);}));
}
function modisToGrid(im,sensor,mode){
  im=ee.Image(im);
  var raw=ee.Image.cat([lstPeriod(im,false,mode),lstPeriod(im,true,mode)]);
  var coarse=raw.reduceResolution({reducer:ee.Reducer.mean(),maxPixels:512,bestEffort:false})
    .reproject({crs:CRS,crsTransform:GRID}).toFloat();
  return coarse.set('system:index',ee.String(sensor).cat('_')
    .cat(ee.Date(im.get('system:time_start')).format('YYYYMMdd')));
}
function modisSeries(sensor,year,mode){
  var coll=ee.ImageCollection(MODIS[sensor]).filterBounds(REGION),selected;
  if(mode==='LST_WINTER'){
    var winter=coll.filterDate(year+'-01-01',year+'-03-01');
    var end=coll.filterDate(year+'-11-01',(year+1)+'-01-01');
    selected=winter.merge(end);
  }else{selected=coll.filterDate(year+'-03-01',year+'-11-01');}
  return selected.sort('system:time_start').map(function(im){return modisToGrid(im,sensor,mode);});
}
function exportModis(year,mode){
  checkYear(year);
  var t=modisSeries('TERRA',year,mode),a;
  var stack=t.toBands();
  if(year>=2002){
    a=modisSeries('AQUA',year,mode);
    stack=stack.addBands(a.toBands());
  }
  // Winter incl Jan-Feb and Nov-Dec: at most 121*2*2*5=2420 bands.
  // QC extra only Mar-Oct: <=245*2*2*5=4900 bands.
  var label='FDV46_'+mode+'_'+year+'_ERA01';
  exportImg(stack,label);
}
function vaporPressure(tc){return tc.multiply(17.27).divide(tc.add(237.3)).exp().multiply(.6108);}
function vpdHourly(im){
  im=ee.Image(im);
  var T=im.select('temperature_2m').subtract(273.15);
  var Td=im.select('dewpoint_temperature_2m').subtract(273.15);
  return vaporPressure(T).subtract(vaporPressure(Td)).max(0).rename('vpd_hourly_mean_kPa');
}
function eraDayFields(im){
  im=ee.Image(im);
  var date=ee.Date(im.get('system:time_start'));
  var t=im.select('temperature_2m').subtract(273.15);
  var td=im.select('dewpoint_temperature_2m').subtract(273.15);
  var vpd;
  if(VPD_MODE==='HOURLY_MEAN'){
    var hours=ERA_HOUR.filterDate(date,date.advance(1,'day')).select(['temperature_2m','dewpoint_temperature_2m']);
    var trueVPD=hours.map(vpdHourly);
    vpd=ee.Image(ee.Algorithms.If(hours.size().gt(0),trueVPD.mean(),
      ee.Image.constant(0).updateMask(ee.Image.constant(0)).rename('vpd_hourly_mean_kPa')))
      .rename('vpd_hourly_mean_kPa');
  }else{
    vpd=vaporPressure(t).subtract(vaporPressure(td)).max(0).rename('vpd_daily_proxy_kPa');
  }
  return ee.Image.cat([
    t.rename('t2m_C'),td.rename('td2m_C'),
    im.select('temperature_2m_max').subtract(273.15).rename('tmax_C'),
    im.select('temperature_2m_min').subtract(273.15).rename('tmin_C'),
    im.select('total_precipitation_sum').multiply(1000).rename('precip_mm'),
    im.select('u_component_of_wind_10m').rename('u10_ms'),
    im.select('v_component_of_wind_10m').rename('v10_ms'),
    im.select('surface_solar_radiation_downwards_sum').divide(86400).rename('swdown_Wm2'),
    im.select('surface_net_solar_radiation_sum').divide(86400).rename('netSW_Wm2'),
    im.select('surface_net_thermal_radiation_sum').divide(86400).rename('netLW_Wm2'),
    im.select('surface_latent_heat_flux_sum').divide(86400).rename('latent_down_Wm2'),
    im.select('surface_sensible_heat_flux_sum').divide(86400).rename('sensible_down_Wm2'),
    vpd
  ]).toFloat().set('system:index',date.format('YYYYMMdd'));
}
function export2025Tail(){
  var y=2025, t=ee.ImageCollection(MODIS.TERRA).filterBounds(REGION)
    .filterDate('2025-01-01','2025-03-01').sort('system:time_start')
    .map(function(im){return modisToGrid(im,'TERRA','LST_WINTER');});
  var a=ee.ImageCollection(MODIS.AQUA).filterBounds(REGION)
    .filterDate('2025-01-01','2025-03-01').sort('system:time_start')
    .map(function(im){return modisToGrid(im,'AQUA','LST_WINTER');});
  exportImg(t.toBands().addBands(a.toBands()),'FDV46_LST_2025_JANFEB_FOLLOWUP_BUFFER');
}
function export2025EraTail(){
  var sub=ERA_DAY.filterDate('2025-01-01','2025-03-01').filterBounds(REGION)
    .sort('system:time_start').map(eraDayFields);
  exportImg(sub.toBands(),
    'FDV46_ERA_DAILY13_'+VPD_MODE+'_2025_JANFEB_BUFFER');
}
function exportEraDaily(year){
  checkYear(year);
  // Actual 365 or 366 UTC calendar days, unlike RZSM fixed no-leap pentads.
  var src=ERA_DAY.filterDate(year+'-01-01',(year+1)+'-01-01')
    .filterBounds(REGION).sort('system:time_start').map(eraDayFields);
  // 366*13 = 4758 bands, within 5000; hourly VPD costs substantially more.
  var stack=src.toBands();
  var label='FDV46_ERA_DAILY13_'+VPD_MODE+'_'+year+'_ERA01';
  exportImg(stack,label);
}
function exportLandcover(){
  var bands=[];
  // LC_Type1 IGBP classes: 0 unclassified/fill (if explicitly valid); 1..5 forest; 6..7 shrub; 8..9 savanna;
  // 10 grass;11 wetland;12,14 crops/mosaic;13 urban;15 snow;16 barren;17 water.
  for(var y=2001;y<=2024;y++){
    var raw=ee.Image(LC.filterDate(y+'-01-01',(y+1)+'-01-01').first()).select('LC_Type1');
    var valid=raw.mask().gt(0).unmask(0);
    var mode=raw.reduceResolution({reducer:ee.Reducer.mode(),maxPixels:1024})
      .reproject({crs:CRS,crsTransform:GRID}).rename('lc_'+y+'_igbp_mode');
    var cls=[
      ['forest',raw.gte(1).and(raw.lte(5))],
      ['shrub',raw.eq(6).or(raw.eq(7))],
      ['savanna',raw.eq(8).or(raw.eq(9))],
      ['grass',raw.eq(10)],
      ['wetland',raw.eq(11)],
      ['crop_mosaic',raw.eq(12).or(raw.eq(14))],
      ['urban',raw.eq(13)],
      ['snow_ice',raw.eq(15)],
      ['barren',raw.eq(16)],
      ['water',raw.eq(17)],
      ['unclassified',raw.eq(0)]
    ];
    var fractions=ee.Image.cat(cls.map(function(c){
      return ee.Image(c[1]).toFloat().updateMask(raw.mask())
        .reduceResolution({reducer:ee.Reducer.mean(),maxPixels:1024})
        .reproject({crs:CRS,crsTransform:GRID}).rename('lc_'+y+'_'+c[0]+'_fraction');
    }));
    var validFrac=valid.reduceResolution({reducer:ee.Reducer.mean(),maxPixels:1024})
      .reproject({crs:CRS,crsTransform:GRID}).rename('lc_'+y+'_valid_fraction');
    bands.push(mode.addBands(fractions).addBands(validFrac));
  }
  exportImg(ee.Image.cat(bands),'FDV461_MCD12Q1_IGBP_FRACTIONS_MODE_2001_2024_CORRECT_IGBP');
}
function exportForYear(year){
  checkYear(year);
  exportModis(year,'LST_WINTER');
  exportEraDaily(year);
  if(INCLUDE_EXTRA_QC)exportModis(year,'QC_EXTRA');
}
if(['SMOKE','BATCH','ALL_24','ONE_PRODUCT'].indexOf(MODE)<0)throw Error('Bad MODE');
if(['HOURLY_MEAN','DAILY_PROXY'].indexOf(VPD_MODE)<0)throw Error('Bad VPD_MODE');
if(MODE==='SMOKE'){
  // Scientific smoke: two products + optional QC for one year, no land cover.
  exportForYear(TEST_YEAR);
}else if(MODE==='BATCH'){
  if(BATCH_YEARS.length<1||BATCH_YEARS.length>3)throw Error('BATCH size 1-3');
  BATCH_YEARS.forEach(exportForYear);
}else if(MODE==='ALL_24'){
  // CAUTION: 49 or 73 tasks in Code Editor may freeze browser; use Python
  // managed queue in package when you need single-command unattended execution.
  for(var y=2001;y<=2024;y++)exportForYear(y);
  exportLandcover();
  if(INCLUDE_2025_TAIL){export2025Tail();export2025EraTail();}
}else{
  if(ONLY_PRODUCT==='LANDCOVER')exportLandcover();
  else if(ONLY_PRODUCT==='BUFFER_2025'){export2025Tail();export2025EraTail();}
  else if(ONLY_PRODUCT==='LST_WINTER'||ONLY_PRODUCT==='MET_DAILY'||ONLY_PRODUCT==='QC_EXTRA'){
    var years=BATCH_YEARS.length?BATCH_YEARS:[TEST_YEAR];
    years.forEach(function(y){checkYear(y);
      if(ONLY_PRODUCT==='LST_WINTER')exportModis(y,'LST_WINTER');
      if(ONLY_PRODUCT==='MET_DAILY')exportEraDaily(y);
      if(ONLY_PRODUCT==='QC_EXTRA')exportModis(y,'QC_EXTRA');
    });
  }else throw Error('Invalid ONLY_PRODUCT');
}
print('GEE export plans are queued, not started; 24 years=48 (+24 optional QC) +1 landcover (+2 optional 2025 buffer) tasks.');
print('Aqua nonexistent before 2002-07-04. Never fabricate 2001/early-2002 Aqua rows.');
print('No separate missing-date calculation needed for primary calendar: Jan-Dec MODIS covered.');
