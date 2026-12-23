/** FD-THERMAL V4.0 | Native full-basin hydrology. User runs in Code Editor.
 * No LST, vegetation/ecozone mask, event selection or cloud completion claims.
 * First run GRID_PREFLIGHT, download its two small outputs, then run HYDROLOGY.
 * HYDROLOGY repeats the real count before making any annual task.
 * Retry: queue only failed YEARS_TO_QUEUE; omit completed years explicitly.
 */
var RUN_STAGE = 'GRID_PREFLIGHT'; // GRID_PREFLIGHT or HYDROLOGY
var YEARS_TO_QUEUE = [2001];     // <=4 per run, independent annual tasks
var COMPLETED_YEARS = [];       // user-maintained, confirmed downloaded years
var DRIVE_FOLDER = 'FD_THERMAL_V40_FULL_BASIN_HYDROLOGY';
var BASIN_ASSET = 'REPLACE_WITH_YOUR_AUTHORIZED_BASIN_ASSET';
var ENABLE_EXPORT_TASK_CREATION = false;
if (!ENABLE_EXPORT_TASK_CREATION || BASIN_ASSET.indexOf('REPLACE_WITH_') === 0) {
  throw new Error('Configure the basin asset and explicitly enable task creation in the Earth Engine Code Editor.');
}
var SOURCE = 'ECMWF/ERA5_LAND/DAILY_AGGR';
var EXPECTED_GEOMETRY_GRID_N = null;
var FROZEN96_SITE_IDS = [];
if (!EXPECTED_GEOMETRY_GRID_N || Math.floor(EXPECTED_GEOMETRY_GRID_N) !== EXPECTED_GEOMETRY_GRID_N ||
    EXPECTED_GEOMETRY_GRID_N < 1 || FROZEN96_SITE_IDS.length !== 96 ||
    !FROZEN96_SITE_IDS.every(function(key, i, keys) { return key && keys.indexOf(key) === i; })) {
  throw new Error('Supply the authorized geometry count and all 96 unique pilot grid identifiers.');
}
var EXPECTED_TRANSFORM = [0.1,0,-180.05,0,-0.1,90.05];
var SRC = ee.ImageCollection(SOURCE);
var REF = ee.Image(SRC.filterDate('2001-01-01','2001-01-02').first());
var PROJ = REF.select('volumetric_soil_water_layer_1').projection();
var PROJ_INFO = PROJ.getInfo();
if (PROJ_INFO.crs !== 'EPSG:4326') throw Error('STOP_NATIVE_CRS_MISMATCH');
EXPECTED_TRANSFORM.forEach(function(v,i){
  if(Math.abs(PROJ_INFO.transform[i]-v)>1e-9) throw Error('STOP_NATIVE_TRANSFORM_MISMATCH: do not resample or change pilot alignment.');
});
var BASIN_FC = ee.FeatureCollection(BASIN_ASSET);
var BASIN = BASIN_FC.geometry(); // all features; never first() or ecology clip
var REGION = BASIN.bounds(10).buffer(20000,10).bounds(10);
var soilBands=['volumetric_soil_water_layer_1','volumetric_soil_water_layer_2','volumetric_soil_water_layer_3'];
var land = REF.select(soilBands).mask().reduce(ee.Reducer.min()).unmask(0).rename('land_valid_support');
var samples=ee.Image.pixelCoordinates(PROJ).addBands(land).sample({
  region:REGION,projection:PROJ,geometries:true,dropNulls:false,tileScale:4
});
var GRID=ee.FeatureCollection(samples.map(function(f){
  f=ee.Feature(f);var xy=f.geometry().coordinates();
  var lon=ee.Number(xy.get(0)),lat=ee.Number(xy.get(1));
  var gx=lon.add(180.05).divide(.1),gy=ee.Number(90.05).subtract(lat).divide(.1);
  var x2=gx.multiply(2).round(),y2=gy.multiply(2).round();
  var footprint=ee.Geometry.Rectangle([lon.subtract(.05),lat.subtract(.05),lon.add(.05),lat.add(.05)],'EPSG:4326',false);
  var intersection=footprint.intersection(BASIN,10,ee.Projection('EPSG:6933'));
  var a=footprint.area(10,ee.Projection('EPSG:6933'));
  var ia=intersection.area(10,ee.Projection('EPSG:6933'));
  return ee.Feature(footprint,{
    site_id:ee.String('ERA_X2_').cat(x2.format('%d')).cat('_Y2_').cat(y2.format('%d')),
    grid_x:x2.divide(2),grid_y:y2.divide(2),native_column:gx.subtract(.5).round(),native_row:gy.subtract(.5).round(),
    lon:lon,lat:lat,west:lon.subtract(.05),east:lon.add(.05),south:lat.subtract(.05),north:lat.add(.05),
    cell_area_km2:a.divide(1e6),basin_intersection_area_km2:ia.divide(1e6),basin_intersection_fraction:ia.divide(a),
    center_inside_basin:BASIN.contains(f.geometry(),10),land_valid_support:f.get('land_valid_support'),
    land_support_status:'ACTUAL_2001_01_01_SOIL3_MASK_SNAPSHOT_NOT_TEMPORAL_COMPLETENESS',
    grid_status:'ACTUAL_GEE_ASSET_NATIVE_GRID',boundary_source:BASIN_ASSET,source_crs:PROJ_INFO.crs,
    native_transform:JSON.stringify(PROJ_INFO.transform),boundary_area_km2:BASIN.area(10,ee.Projection('EPSG:6933')).divide(1e6),
    boundary_feature_count:BASIN_FC.size(),grid_selection:'ALL_POSITIVE_FOOTPRINT_INTERSECTIONS_NO_ECO_MASK',
    snapshot_date:'2001-01-01',hydrology_source:SOURCE
  });
})).filter(ee.Filter.gt('basin_intersection_area_km2',0));
var summary=ee.Dictionary({feature_n:BASIN_FC.size(),geometry_grid_n:GRID.size(),
  snapshot_soil_supported_grid_n:GRID.filter(ee.Filter.gt('land_valid_support',0)).size(),
  pilot96_present_n:GRID.filter(ee.Filter.inList('site_id',FROZEN96_SITE_IDS)).size(),
  duplicate_site_n:GRID.size().subtract(GRID.aggregate_count_distinct('site_id')),
  basin_area_km2:BASIN.area(10,ee.Projection('EPSG:6933')).divide(1e6),
  native_crs:PROJ_INFO.crs,native_transform:PROJ_INFO.transform,source:SOURCE});
print('V40_ACTUAL_GRID_PREFLIGHT (not 24-year completeness)',summary);

function mmdd(p){var d=new Date(Date.UTC(2001,0,1+5*p));return [d.getUTCMonth()+1,d.getUTCDate()];}
function onePentad(y,p){
  var a=mmdd(p),b=mmdd(p+1),start=ee.Date.fromYMD(y,a[0],a[1]);
  var end=p===72?ee.Date.fromYMD(y+1,1,1):ee.Date.fromYMD(y,b[0],b[1]);
  var five=SRC.filterDate(start,end);
  if(y%4===0&&(y%100!==0||y%400===0)&&p===11){
    five=five.filter(ee.Filter.not(ee.Filter.date(ee.Date.fromYMD(y,2,29),ee.Date.fromYMD(y,3,1))));
  }
  var names=['sm0_7','sm7_28','sm28_100','t2m_C','precip5_mm'];
  var rawNames=soilBands.concat(['temperature_2m','total_precipitation_sum']);
  var values=ee.Image.cat([
    five.select(soilBands[0]).mean(),five.select(soilBands[1]).mean(),five.select(soilBands[2]).mean(),
    five.select('temperature_2m').mean().subtract(273.15),five.select('total_precipitation_sum').sum().multiply(1000)
  ]).rename(names);
  var counts=five.select(rawNames).count().unmask(0).rename(names.map(function(n){return 'n_'+n;}));
  var image=values.addBands(counts).addBands(ee.Image.constant(five.size()).rename('n_daily_images'));
  var prefix='p'+('00'+(p+1)).slice(-3)+'_';
  return image.rename(names.concat(names.map(function(n){return 'n_'+n;})).concat(['n_daily_images']).map(function(n){return prefix+n;}));
}
function exportYear(y){
  var pieces=[];for(var p=0;p<73;p++)pieces.push(onePentad(y,p));
  // Native full cells, including partial border cells. Do NOT clip(BASIN):
  // clipping by center would silently lose cells whose footprints intersect.
  // Double preserves original V3 numerical precision for event replay.
  var annual=ee.Image.cat(pieces).toDouble().unmask(-9999,false);
  Export.image.toDrive({image:annual,description:'V40_ERA5_NATIVE_'+y,
    fileNamePrefix:'V40_ERA5_NATIVE_'+y,folder:DRIVE_FOLDER,region:REGION,
    crs:PROJ_INFO.crs,crsTransform:PROJ_INFO.transform,maxPixels:1e9,
    shardSize:256,fileDimensions:1024,skipEmptyTiles:false,fileFormat:'GeoTIFF',
    formatOptions:{cloudOptimized:true,noData:-9999}});
  print('CREATED_TASK_NOT_RUN',y,'803 bands =73*(5 values+5 counts+1 image count)');
}
summary.evaluate(function(info,error){
  if(error)throw Error('STOP_GRID_PREFLIGHT_COMPUTATION: '+error);
  if(!info||info.feature_n<1||info.geometry_grid_n<1||info.snapshot_soil_supported_grid_n<1||info.duplicate_site_n!==0)throw Error('STOP_INVALID_GRID_PREFLIGHT');
  print('MEASURED geometry / snapshot-supported grid count',info.geometry_grid_n,info.snapshot_soil_supported_grid_n);
  print('The full-basin event count is PENDING until actual24-year downloads and local frozen-rule processing.');
  if(RUN_STAGE==='GRID_PREFLIGHT'){
    Export.table.toDrive({collection:GRID,description:'V40_ACTUAL_NATIVE_GRID_PREFLIGHT',fileNamePrefix:'V40_ACTUAL_NATIVE_GRID_PREFLIGHT',folder:DRIVE_FOLDER,fileFormat:'CSV',selectors:[
      'site_id','grid_x','grid_y','native_column','native_row','lon','lat','west','east','south','north',
      'cell_area_km2','basin_intersection_area_km2','basin_intersection_fraction','center_inside_basin','land_valid_support','land_support_status',
      'grid_status','boundary_source','source_crs','native_transform','boundary_area_km2','boundary_feature_count','grid_selection','snapshot_date','hydrology_source']});
    Export.table.toDrive({collection:ee.FeatureCollection([ee.Feature(BASIN,{asset:BASIN_ASSET})]),description:'V40_ACTUAL_BASIN_GEOMETRY',fileNamePrefix:'V40_ACTUAL_BASIN_GEOMETRY',folder:DRIVE_FOLDER,fileFormat:'GeoJSON'});
  }else if(RUN_STAGE==='HYDROLOGY'){
    if(info.geometry_grid_n!==EXPECTED_GEOMETRY_GRID_N||info.pilot96_present_n!==96)throw Error('STOP_BOUNDARY_OR_NATIVE_ALIGNMENT_DIFFERENCE: inspect downloaded preflight, do not change scientific definitions.');
    if(YEARS_TO_QUEUE.length>4)throw Error('Queue at most4 annual tasks per run; retain the same24-year plan.');
    var seen={};YEARS_TO_QUEUE.forEach(function(y){
      if(y<2001||y>2024||Math.floor(y)!==y||seen[y])throw Error('Invalid/duplicate export year');seen[y]=true;
      if(COMPLETED_YEARS.indexOf(y)>=0){print('SKIP_CONFIRMED_COMPLETED_YEAR',y);return;}
      exportYear(y);
    });
  }else{throw Error('RUN_STAGE must be GRID_PREFLIGHT or HYDROLOGY');}
});
