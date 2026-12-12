// node plot.mjs ABSOLUTE_PATH_TO_PPT_READY_RESULTS [preview_directory]
import fs from "node:fs/promises";
import assert from "node:assert/strict";
import { Workbook, SpreadsheetFile, FileBlob } from "@oai/artifact-tool";
const [folder, preview] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(folder+"/chart_data.json","utf8"));
const wb=Workbook.create(), s=wb.worksheets.add("QFES"), r=a=>s.getRange(a);
const font="Helvetica Neue", ink="#233B50", blue="#336B87", teal="#267665";
const number="0.0000", change='"+ "0.0000;"− "0.0000;0.0000';
const set=(a,v)=>{r(a).values=[[v]];};
s.showGridLines=false;
r("A2:H66").format.font={name:font,size:10,color:"#000000"};
r("A2:H66").format.verticalAlignment="center";
r("A2:H66").format.rowHeight=14;
r("A:A").format.columnWidth=2.83203125;
r("B:H").format.columnWidth=16;
r("B:B").format.columnWidth=23;
r("B2:H2").format.borders={bottom:{style:"thin",color:ink}};
r("B2:H2").format.rowHeight=24;
set("B2","VideoUFO FULL  |  不同证据条数下的字幕得分");
r("B2").format.font={name:font,size:14,bold:true,color:ink};
set("B3",s.name);
const band=(n,fields)=>{
  set("A"+n,"x");
  r("A"+n).format.font={name:font,size:10,color:blue};
  const z=r("B"+n+":H"+n);
  z.values=[fields];z.format.fill="#F2F2F2";
  z.format.font={name:font,size:10,bold:true,color:ink};
  z.format.horizontalAlignment="center";
};
const note=(n,str)=>{set("B"+n,str);r("B"+n).format.font={name:font,size:10,color:ink};};
note(5,"test2690   ·   CIDEr ×100    |    相对同一 k 的 Original 计算增益。交互为 k=7 增益减去 k=5 增益。");
band(7,["方法","k=5","k=7","k=5 增益","k=7 增益","交互","自身变化"]);
const labels=["Original","F1 整句","F2A 随机","F2B 随机","F3 文本","F4 视觉","F5 联合"];
const splits=["test2690","dev300","test2990"];
const keys=splits.flatMap(x=>[x+"_k5",x+"_k7"]);
assert.equal(data.rows.length,14);
for (const [j,name] of ["videoufo_full","msrvtt_orig"].entries()){
  const top=41+j*10;
  note(top-1,(j===0?"VideoUFO FULL":"MSR-VTT")+"   ·   "+data.sha.slice(0,7)+"   |   QFES_K5_K7_RESULTS.csv 对应的逐条 CIDEr 均值，空白表示该次快照未交付。");
  band(top,["方法","2690 · k=5","2690 · k=7","dev · k=5","dev · k=7","2990 · k=5","2990 · k=7"]);
  const lines=data.rows.filter(t=>t.database===name);
  assert.deepEqual(lines.map(x=>x.method),labels.map(x=>x.split(" ")[0]));
  r("B"+(top+1)+":H"+(top+7)).values=lines.map((t,i)=>[labels[i],...keys.map(k=>t[k])]);
  const nums=r("C"+(top+1)+":H"+(top+7)); nums.setNumberFormat(number);
  nums.format.font={name:font,size:10,color:"#0000FF"};
}
r("B8:D8").formulas=[["=B42","=C42","=D42"]];r("B8:D14").fillDown();
r("C8:D14").setNumberFormat(number);
r("E9:G9").formulas=[["=C9-C$8","=D9-D$8","=F9-E9"]];r("E9:G14").fillDown();
r("H8").formulas=[["=D8-C8"]];r("H8:H14").fillDown();
r("E8:H14").setNumberFormat(change);
note(16,"自身变化为同一方法从 5 条增至 7 条时的分数变化。交互仅作探索，表中数字为点估计。");
band(18,["分组","F4 · k=5","F5 · k=5","F4 · k=7","F5 · k=7","k=5 差值","k=7 差值"]);
r("B19:B21").values=splits.map(x=>[x]);
r("C19:H21").formulas=[["C","D"],["E","F"],["G","H"]].map(([a,b],i)=>["="+a+"47","="+a+"48","="+b+"47","="+b+"48","=D"+(19+i)+"-C"+(19+i),"=F"+(19+i)+"-E"+(19+i)]);
r("C19:F21").setNumberFormat(number);r("G19:H21").setNumberFormat(change);
note(23,"差值为 F5 减 F4。test2990 包含 dev300，各组单独计算 IDF，不能将三行视为三次独立复现。");
note(38,"数据来自 "+data.time.slice(0,10)+" "+data.time.slice(11,16)+" 北京时间的交付快照。各差值均用未舍入分数计算。");
note(60,"F2A 和 F2B 为两个随机种子。检验使用每条视频的双种子均值。完整区间见 QFES_BUDGET_INTERACTION_REPORT.md。");
function chart(first,last,series,start,end,title){
  const ch=s.charts.add("bar");
  ch.setPosition(start,end);ch.title=title;
  ch.titleTextStyle.fontSize=13;ch.titleTextStyle.typeface=font;
  for (const [i,col] of series.entries()){
    const z=ch.series.add(["k=5","k=7"][i]);
    z.categoryFormula="QFES!$B$"+first+":$B$"+last;
    z.formula="QFES!$"+col+"$"+first+":$"+col+"$"+last;
    z.fill=[ink,teal][i];
  }
  ch.hasLegend=true;const textStyle={typeface:font,fontSize:12};
  ch.legend={position:"top",textStyle};
  ch.xAxis={axisType:"textAxis",textStyle,tickLabelPosition:"low"};
  ch.yAxis={numberFormatCode:"0.0",numberFormatSourceLinked:false,textStyle};
}
chart(9,14,["E","F"],"B25","E36","相对 Original 的增益（CIDEr ×100）");
chart(19,21,["G","H"],"F25","H36","联合减视觉（CIDEr ×100）");
band(62,["k=7 · test2690","FULL 原始","FULL 删后","FULL 增益","MSR 原始","MSR 删后","MSR 增益"]);
r("B63:B64").values=[["F1 整句"],["F2 双种子均值"]];
r("C63:H64").formulas=[["=D42","=D43","=D63-C63","=D52","=D53","=G63-F63"],["=D42","=AVERAGE(D44:D45)","=D64-C64","=D52","=AVERAGE(D54:D55)","=G64-F64"]];
r("C63:H64").setNumberFormat(number); r("E63:E64").setNumberFormat(change);r("H63:H64").setNumberFormat(change);
note(66,"跨库比较仅作探索。检索库与证据条数都可能影响删减收益。");
wb.recalculate();
console.log((await wb.inspect({kind:"table",range:"QFES!B7:H14",include:"values,formulas",tableMaxRows:8,tableMaxCols:7,maxChars:1200})).ndjson);
console.log((await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:20}})).ndjson);
if(preview){
  const b=await wb.render({sheetName:s.name,range:"A1:I67",scale:1,format:"png"});
  await fs.writeFile(preview+"/QFES.png",new Uint8Array(await b.arrayBuffer()));
}
const file=folder+"/QFES.xlsx";
await (await SpreadsheetFile.exportXlsx(wb)).save(file);
const copy=await SpreadsheetFile.importXlsx(await FileBlob.load(file));
const cs=copy.worksheets.getItem("QFES"),v=a=>cs.getRange(a).values[0][0];
assert.equal(cs.charts.items.length,2);
const eq=(x,y)=>assert.ok(Math.abs(x-y)<1e-9,JSON.stringify([x,y]));
for(const [i,x] of data.rows.entries())for(const [j,k] of keys.entries()){
  const a="CDEFGH"[j]+(42+i+(i>=7?3:0));
  if(x[k]===null) assert.ok(v(a)==null);else eq(v(a),x[k]);
}
eq(v("G14"),v("D48")-v("D42")-v("C48")+v("C42"));
const initial=v("C48"),g=v("G19"),h=v("G14");
cs.getRange("C48").values=[[initial+1]];copy.recalculate();
eq(v("G19"),g+1);eq(v("G14"),h-1);
cs.getRange("C48").values=[[initial]];copy.recalculate();eq(v("G14"),h);
console.log("PASS input and chart references, editable copy test",g,h);
