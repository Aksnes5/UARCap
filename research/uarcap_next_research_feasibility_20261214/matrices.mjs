import {Workbook, SpreadsheetFile} from '@oai/artifact-tool'
import fs from 'node:fs/promises'
const folder='research/uarcap_next_research_feasibility_20261214/'
const read=async f=>JSON.parse(await fs.readFile(folder+f,'utf8'))
const {rows,weights}=await read('RANK_INPUTS.json')
const lit=[...(await Workbook.fromCSV(await fs.readFile(folder+'LITERATURE_DATABASE.csv','utf8'),{sheetName:'source'})).worksheets.getItemAt(0).getUsedRange().values]
if(lit.length!==44||lit[0].length!==34)throw Error(JSON.stringify([lit.length,lit[0].length]))
const font={name:'Helvetica Neue',size:10,color:'#233B50'}
const col=n=>n>26?'A'+col(n-26):String.fromCharCode(64+n)
const output='../auditdata/outputs/feasibility14'
await fs.mkdir(output,{recursive:true})
for (let which of ['CANDIDATE_RESEARCH_DIRECTION_MATRIX','RELATED_WORK_NOVELTY_MATRIX']){
 const wb=Workbook.create()
 function view(name,title,head,body,widths,start,freeze){
 const sh=wb.worksheets.add(name),r=a=>sh.getRange(a),last=col(head.length+1),end=start+body.length
 sh.showGridLines=false
 const block=r('B2:'+last+end)
 block.format.font=font;block.format.verticalAlignment='center'
 r('A1').format.columnWidth=2.83203125
 r('B2').values=[[title]];r('B2').format.font={...font,size:14,bold:true}
 r('B2:'+last+'2').format.borders={bottom:{style:'thin',color:'#ACC7D5'}}
 r('B2').format.rowHeight=22
 r('B3').values=[[name]]
 r('B'+start+':'+last+end).values=[head,...body]
 const header=r('B'+start+':'+last+start)
 for(let i=0;i<head.length;i++)r(col(i+2)+'5').format.columnWidth=widths[i]
 const tb=sh.tables.add('B'+start+':'+last+end,true,'Data'+start+freeze)
 tb.style='TableStyleLight1';tb.showFilterButton=true
 header.format.fill='#F2F2F2';header.format.font={...font,bold:true};header.format.horizontalAlignment='center';header.format.rowHeight=14
 r('A'+start).values=[['x']];r('A'+start).format.font={...font,color:'#CEDBE2'}
 const data=r('B'+(start+1)+':'+last+end);data.format.wrapText=true
 for(let i=0;i<body.length;i++){
 let z=r('B'+(i+start+1)+':'+last+(i+start+1))
 if(i%2===0)z.format.fill='#EEF5F8'
 const h=Math.max(...body[i].map((x,c)=>Math.ceil([...String(x)].reduce((a,t)=>a+(t.charCodeAt(0)>255?2.25:1.07),0)/(widths[c]*.87))))
 z.format.rowHeight=14*h
 }
 sh.freezePanes.freezeRows(start);sh.freezePanes.freezeColumns(freeze)
 return sh
 }
 if(which.startsWith('CAN')){
 const sh=view('优先级','方法研究优先级（满分 10 分）',['方向','总分','名次','创新','性能潜力','论文完整性','泛化','复用','低成本','可复现','主要依据','主要不确定性'],rows.map(x=>[x[0],null,null,...x.slice(1)]),[36,12,12,11,16,18,12,12,14,14,46,52],7,2)
 const r=x=>sh.getRange(x)
 r('B5').values=[['权重合计']];r('C5').formulas=[['=SUM(E5:K5)']]
 r('E5:K5').values=[weights[0].map(v=>v/100)]
 r('C5:K5').setNumberFormat('0%')
 for(let a of ['E5:K5','E8:K22'])r(a).format.fill='#FFF1CC'
 r('C8:D22').formulas=rows.map((x,i)=>['=ROUND(SUMPRODUCT(E'+(i+8)+':K'+(i+8)+',$E$5:$K$5),2)','=RANK(C'+(i+8)+',$C$8:$C$22,0)'])
 r('C8:C22').setNumberFormat('0.00');r('C8:K22').format.horizontalAlignment='right'
 r('C8:C22').format.font={...font,bold:true,color:'#336B87'}
 r('E8:K22').dataValidation={rule:{type:'whole',operator:'between',formula1:0,formula2:10}}
 r('E5:K5').dataValidation={rule:{type:'decimal',operator:'between',formula1:0,formula2:1}}
 r('C5').conditionalFormats.add('cellIs',{operator:'notEqual',formula:1,format:{fill:'#FFE1DF'}})
 r('E8').values=[[7]];wb.recalculate();console.log('changed',r('C8').values);r('E8').values=[[8]]
 }else{
 for(const [sn,title,idx,wd] of [['技术比较','检索、融合与验证的创新重合度',[0,20,21,22,9,10,11,12,13,14,15,16,17,18,19,23,24,25,26,27,28,29,30,31,32,33],[29,14,32,44,24,28,22,28,28,24,...Array(16).fill(28)]],['出版记录','出版记录与原文入口',[0,1,2,3,4,5,6,7,8],[29,68,64,35,31,20,36,53,48]]]){
 let vals=lit.map(x=>idx.map(i=>x[i]))
 let sh=view(sn,title,vals[0],vals.slice(1),wd,5,sn=='技术比较'?2:3)
 if(sn=='出版记录')sh.getRange('I6:J48').format.font={...font,underline:'single',color:'#336B87'}
 }
 }
 wb.recalculate()
 console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',options:{useRegex:true,maxResults:5}})).ndjson)
 for(const sh of wb.worksheets.items){
 console.log((await wb.inspect({kind:'table',range:sh.name+'!B5:F9',tableMaxRows:4,tableMaxCols:4,maxChars:400})).ndjson)
 const png=await wb.render({sheetName:sh.name,range:sh.name==='优先级'?'A1:K12':'A1:E9',scale:1,format:'png'})
 await fs.writeFile('../auditdata/'+sh.name+'.png',new Uint8Array(await png.arrayBuffer()))
 }
 await (await SpreadsheetFile.exportXlsx(wb)).save(output+'/'+which+'.xlsx')
}
