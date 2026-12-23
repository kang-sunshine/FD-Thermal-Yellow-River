/**
 * FD-THERMAL V4.4.1 | MOD11A1 + MYD11A1 | ONE annual ERA 0.1 deg GeoTIFF per year.
 * Purpose: 24 total annual tasks (2001-2024) for March 1--October 31.
 * ONE_YEAR defaults to scientific smoke: 2003 -> one 4900-band annual export.
 * FIX 2026-10-25: use 256x256 GeoTIFF files, 64x64 compute shards; original
 * 1024x1024x4900xFloat32 was 20,552,089,600 bytes > 16 GiB/file limit.
 * No changes to MODIS/QC/date/grid/aggregator or 5-field schema.
 * BATCH  uses chosen years (recommend <=2 per Code Editor click, <=4 only if stable).
 * ALL_24 creates 24 tasks but MAY hang Code Editor: not recommended as first attempt.
 * 2001 Aqua is correctly absent; Aqua starts July 4, 2002. NEVER fabricate source images.
 * Inputs/metadata/boundary and MODIS QC method intentionally copied from V4.3.
 * No scientific claims until 2003 annual test is compared with July monthly TIFFs.
 * WARNING: V4.3 20 fields/platform/date -> >5000 combined annual bands.
 * This archive retains five science/QA/provenance fields per day/night/platform;
 * some supplementary diagnostic fields are NOT retained. 24-year scientific
 * conclusions depend on QC0 reconstruction and cloud-availability sensitivity.
 */
var RUN_MODE='ONE_YEAR'; // ONE_YEAR | BATCH | ALL_24
var YEAR=2003;
var BATCH_YEARS=[2001,2002]; // e.g. two years per Code Editor Run
var BASIN_ASSET = 'REPLACE_WITH_YOUR_AUTHORIZED_BASIN_ASSET';
var ENABLE_EXPORT_TASK_CREATION = false;
if (!ENABLE_EXPORT_TASK_CREATION || BASIN_ASSET.indexOf('REPLACE_WITH_') === 0) {
  throw new Error('Configure the basin asset and explicitly enable task creation in the Earth Engine Code Editor.');
}
var DRIVE_FOLDER='FD_THERMAL_V44_MODIS_ANNUAL_TERRA_AQUA';
var CRS='EPSG:4326';
var TRANSFORM=[0.1,0,-180.05,0,-0.1,90.05];
var NO_DATA=-9999;
var MODIS={TERRA:'MODIS/061/MOD11A1',AQUA:'MODIS/061/MYD11A1'};

// Five retained variables per time of day. V4.3's full 10-variable QC products
// remain available ONLY from the monthly source or lossless 47-task fallback.
var KEEP=[
  'candidate_lst_C',
  'native_strict_lst_C',
  'candidate_strict_fraction',
  'recovered_QA0_fraction',
  'candidate_local_solar_hour'
];
var FIELDS=[];
['day_','night_'].forEach(function(p){KEEP.forEach(function(k){FIELDS.push(p+k);});});
var basin=ee.FeatureCollection(BASIN_ASSET).geometry();
// EXACT same export region as V4.3 monthly. No basin clip; preserve full ERA cells.
var REGION=basin.bounds(100).buffer(12000,100).bounds(100);

function fraction(x,name){return ee.Image(x).unmask(0).toFloat().rename(name);}
function strictQC(q){
  return q.bitwiseAnd(3).eq(0)
    .and(q.rightShift(2).bitwiseAnd(3).eq(0))
    .and(q.rightShift(4).bitwiseAnd(3).lte(1))
    .and(q.rightShift(6).bitwiseAnd(3).lte(1));
}
function period(im,isNight){
  var p=isNight?'night_':'day_';
  var lst=im.select(isNight?'LST_Night_1km':'LST_Day_1km');
  var qc=im.select(isNight?'QC_Night':'QC_Day');
  var time=im.select(isNight?'Night_view_time':'Day_view_time');
  var lv=lst.mask().gt(0).unmask(0)
    .and(lst.unmask(-1).gte(7500)).and(lst.unmask(-1).lte(65535));
  var tv=time.mask().gt(0).unmask(0)
    .and(time.unmask(-1).gte(0)).and(time.unmask(-1).lte(240));
  var support=lv.and(tv);
  var qp=qc.mask().gt(0).unmask(0);
  var repaired=support.and(qp.not());
  var qc0=qc.unmask(0).updateMask(support);
  var nativeOK=strictQC(qc).unmask(0).and(support).and(qp);
  var candidateOK=strictQC(qc0).unmask(0).and(support);
  var temp=lst.multiply(0.02).subtract(273.15);
  return ee.Image.cat([
    temp.updateMask(candidateOK).rename(p+'candidate_lst_C'),
    temp.updateMask(nativeOK).rename(p+'native_strict_lst_C'),
    fraction(candidateOK,p+'candidate_strict_fraction'),
    fraction(repaired,p+'recovered_QA0_fraction'),
    time.multiply(0.1).updateMask(candidateOK).rename(p+'candidate_local_solar_hour')
  ]);
}
function projectOne(im,platform){
  im=ee.Image(im);
  var compact=ee.Image.cat([period(im,false),period(im,true)]);
  // Per-band aggregation is the same reducer/target projection as V4.3.
  var reduced=compact.reduceResolution({reducer:ee.Reducer.mean(),maxPixels:512,bestEffort:false})
    .reproject({crs:CRS,crsTransform:TRANSFORM}).toFloat();
  var date=ee.Date(im.get('system:time_start')).format('YYYYMMdd');
  return reduced.set('system:index',ee.String(platform).cat('_').cat(date))
    .copyProperties(im,['system:time_start']);
}
function sensorCollection(platform,year){
  var begin=ee.Date.fromYMD(year,3,1);
  var end=ee.Date.fromYMD(year,11,1);
  return ee.ImageCollection(MODIS[platform]).filterDate(begin,end).filterBounds(REGION)
    .sort('system:time_start')
    .map(function(im){return projectOne(im,platform);});
}
function exportAnnual(year){
  if(year<2001||year>2024||Math.floor(year)!==year)throw Error('Invalid year '+year);
  // The maximum is 245 days * 2 time periods * 5 fields * 2 sensors = 4900 bands.
  var t=sensorCollection('TERRA',year);
  print('TERRA image count '+year+' (<=245, not valid-cell count)',t.size());
  var out=t.toBands();
  if(year>=2002){
    var a=sensorCollection('AQUA',year);
    print('AQUA image count '+year+' (2002 starts Jul04)',a.size());
    out=out.addBands(a.toBands());
  }else{
    print('2001: Aqua did not exist; only Terra bands exported (expected).');
  }
  var label='FDV441_TERRA_AQUA_'+year+'_MAROCT_ERA01_LSTQC5_FIX256';
  // Per output file upper-bound: 256*256*4900*4=1,284,505,600 bytes <16GiB.
  // Original export region is 237x99 native ERA pixels, so usually one file.
  Export.image.toDrive({
    image:out.toFloat().unmask(NO_DATA,false),
    description:label,fileNamePrefix:label,folder:DRIVE_FOLDER,
    region:REGION,crs:CRS,crsTransform:TRANSFORM,
    maxPixels:1e9,shardSize:64,fileDimensions:256,skipEmptyTiles:false,
    fileFormat:'GeoTIFF',formatOptions:{cloudOptimized:true,noData:NO_DATA}
  });
  print('CREATED ONLY (must Start from Tasks)',label);
}
if(['ONE_YEAR','BATCH','ALL_24'].indexOf(RUN_MODE)<0)throw Error('Unknown RUN_MODE');
var years=[];
if(RUN_MODE==='ONE_YEAR'){years=[YEAR];}
if(RUN_MODE==='BATCH'){
  years=BATCH_YEARS;
  if(years.length<1||years.length>4)throw Error('BATCH size must be 1-4 (recommend 1-2)');
}
if(RUN_MODE==='ALL_24'){
  for(var y=2001;y<=2024;y++)years.push(y);
  print('WARNING: ALL_24 may freeze Code Editor; safest execution is BATCH of 1-2 years.');
}
var seen={};years.forEach(function(y){
  if(seen[y])throw Error('Duplicate year '+y);seen[y]=true;
  exportAnnual(y);
});
print('Export tasks created:',years.length,'Total designed coverage: 24 years -> 24 tasks.');
print('Each valid date per sensor: 10 bands (day5+night5). Full year <=4900.');
print('Data band names: PLATFORM_YYYYMMDD_day/night_FIELD.');
print('Aqua NIGHT physical date = product source date + 1 (apply locally only).');
print('Use candidate_strict_fraction>=0.50; preserve recovered_QA0_fraction.');
