/** FD-THERMAL V4.2 | ONLY missing/failed2016 recovery. User runs manually.
 * No export of any accepted year. Two independent parts, retry separately.
 * Source annual raster extent: [95.64999999999998, 31.949999999999996, 119.54999999999998, 42.05]; nativeEPSG4326.
 * A1e-7 degree inward region inset prevents an extra border pixel; it does
 * not resample or alter any retained native pixel or the basin selection.
 */
var ENABLE_EXPORT_TASK_CREATION = false;
var AUTHORIZED_EXPORT_BOUNDS = [];
if (!ENABLE_EXPORT_TASK_CREATION || AUTHORIZED_EXPORT_BOUNDS.length !== 4 ||
    !AUTHORIZED_EXPORT_BOUNDS.every(function(x) { return typeof x === 'number' && isFinite(x); })) {
  throw new Error('Supply the authorized export bounding rectangle and explicitly enable task creation.');
}
var SOURCE='ECMWF/ERA5_LAND/DAILY_AGGR';
var SRC=ee.ImageCollection(SOURCE);
var PROJ_INFO={crs:'EPSG:4326',transform:[0.1,0,-180.05,0,-0.1,90.05]};
var REGION=ee.Geometry.Rectangle(AUTHORIZED_EXPORT_BOUNDS,'EPSG:4326',false);
var soilBands=['volumetric_soil_water_layer_1','volumetric_soil_water_layer_2','volumetric_soil_water_layer_3'];
var DRIVE_FOLDER='FD_THERMAL_V42_2016_RECOVERY';
var PARTS_TO_QUEUE=[0,1]; // remove any part already successfully downloaded
var COMPLETED_PARTS=[]; // e.g. ['P001_P036']; never requeue a confirmed part
var PARTS=[{start:1,end:36,label:'P001_P036'},{start:37,end:73,label:'P037_P073'}];
function mmdd(p){var d=new Date(Date.UTC(2001,0,1+5*p));return [d.getUTCMonth()+1,d.getUTCDate()];}
function onePentad(y,p){
  var a=mmdd(p),b=mmdd(p+1),start=ee.Date.fromYMD(y,a[0],a[1]);
  var end=p===72?ee.Date.fromYMD(y+1,1,1):ee.Date.fromYMD(y,b[0],b[1]);
  var five=SRC.filterDate(start,end);
  if(y%4===0&&(y%100!==0||y%400===0)&&p===11){
    five=five.filter(ee.Filter.date(ee.Date.fromYMD(y,2,29),ee.Date.fromYMD(y,3,1)).not());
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

var seen={};
PARTS_TO_QUEUE.forEach(function(index){
  if((index!==0&&index!==1)||seen[index])throw Error('Only two unique2016 part indices0/1 permitted');seen[index]=true;
  var part=PARTS[index];if(COMPLETED_PARTS.indexOf(part.label)>=0){print('SKIP_COMPLETED_PART',part.label);return;}
  var images=[];for(var p=part.start;p<=part.end;p++)images.push(onePentad(2016,p-1));
  var image=ee.Image.cat(images).toDouble().unmask(-9999,false);
  var label='V42_ERA_2016_'+part.label;
  Export.image.toDrive({image:image,description:label,fileNamePrefix:label,folder:DRIVE_FOLDER,
    region:REGION,crs:PROJ_INFO.crs,crsTransform:PROJ_INFO.transform,maxPixels:1e9,
    shardSize:256,fileDimensions:1024,skipEmptyTiles:false,fileFormat:'GeoTIFF',
    formatOptions:{cloudOptimized:true,noData:-9999}});
  print('CREATED2016_PART_NOT_EXECUTED',part.label,'expectedBands',(part.end-part.start+1)*11);
});
print('2016 p012 explicitly excludes2016-02-29 with the API-corrected Filter instance .not() call.');
print('Each pentad:5 original physical values +5 variable-day counts +1 image-day count.');
print('Download both real parts, then run V42_MERGE_AND_QC_2016.py locally.');
