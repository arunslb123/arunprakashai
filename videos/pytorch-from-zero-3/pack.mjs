import { FILL, clamp, lerp } from '../kit/sheet.mjs';

// Everything here is real. The reader is the one that the block "pack" trains (three rounds, start 1), and the four names are from the test.
// It reads each row to column 20: the note after each column (115 numbers, one character each, 0 to z is -1 to 1), and the country with the highest share there, in percent.
const NAMES = [
  { name: 'saint-bonnet-de-mure', short: 'saint-…', country: 'France', notes: '3kdoaojr9och9oteqnocrnchutanmneleklaked8t9m9ofhpevfwiernchf99frg66a9cbktplgqqiqdpeu6ae57f93qporn77lsjk8eo7pgrng8tbqjhn5fob935k8t8jfnk9f4c8qq4ciehyc9lbipgw1isj97dpailf9bbtbsea4c1om8di6nabjmhxpj4bg5ajhgfaaagidlj9dpevplmkx6vjdi5uem94owrwpui8sjo4heu2mjitfs7ow8eufsfhbg86bknwiacnp39qmoex531afp5cka3p2wdel8dncdqnsifuadn3bjwdcfghroufqgh3gokamdq83wqclwpnito1qhasxdrfrh7o3eueaw8otls9hgn545nhnce8fpdc1fmgzuqq3ottiodtk6bbrnoocsmfbl9tmidvujaof3i7heoqoecjgo79sdtk3r78x2ivnrciqu0frg5w4xnd5jfqurdowlas3n4jtsfio38i834cutpjfgeeqoylwqqly8qoj6us7mw9ums1a9o9a3u84e6fbiku9b5seebecd3fkqdlwpe70bserbqbxbwdfatl3xs7gwjk4mtqcwrbxnopqjiq4fe8j6ga4owjh3brtflsr9a728p8ndq3rt6min8plk6irf5ft6oviip6g6pokied824d6wjtdf2438qtw7smftqvrqwhy5choiil1rpfemrxgbxq5eijngqjffu4qcinkrmhdinosec3nqrdpwpdoae1jte73accrsolrmdlhuf64kn55kk1oc9vmj9c3j45ccn1t9s8qxurka5oubjgjs8jx5bxm7gsndnlqs6hha1cf84jkmi44rf8iem6p2gksfhljh3ej6vinos41ji8rof9hg38a2zsqj5p36s25ajscm5l3v6rfmtndofc6uespk8jrci4ue9bu5wy7yl8vsfjfiooqwvjo1tas6dzeva7atu231lda3jqr38jyormtaxigrwwq6s85k4wa9ttmd6fl2fp4to6acwy24tnv7mjp1qrtkxdudsae57tq7sw6kv8dh5sjgjwkgr11758mqfre2ftlylywr8uaym3cowvexjrvr8l3t2f8qlbid3523hbofsaot29m33dum6wau41erevil1v5xiyf8nowbbu8ni36svlqdlxo9swsyx76r12flk4syl339mkbqom52c2ekgaxw1aq2mhopvif1iai1h597ei4l972u5d5ge6i58mwbq7u24fjufq8ttbnoxdyojtmvpagxhoty5ex2wi2ysmuq4qmfvmes9yjrsbu4wtagwu1f1rrp5mxu3uhy4ni61jkpfzwrjl49hlw3p6ryb3m58c96pz8fpou11s4y4s6r2oqo7vh9qt26len36wq3xy7lq9tmrkyinn514q23stw722wfnsyuaeg5wt8qvks6vqkwvlrdu0jb7s9u37fc2o5w6ujfo93g10euupu6x087ajqp99vejsysgsdp9qcciwe5mwgkuhwo4uwhwrhuteqj5s1wpsdangpijet9552rml7yxr69bsdjuc7jafgxtw9td3m5x667wmc2e92ef5syf5nxb14lct2o4v4xtxjnfbpsbm47o77un8ri3sq2imqyyaaq10fv72xuk543ek8jso365aop6exxr4mmlvjsvcg1l2jkc243h71n6y5ueff23991cyylr6q09gp9qjsjyotpygww2wpehl8x2kux9uz8yt3ytiwpjymgxjeb1ywxb1umrdacxi110xf4ivyp6ejthxwt3s7ppuysmm36n4w1okxu8aa32264pz68byg32pcwedgs6bwvfspirp3o77t51wy6qxats4xllswmpt928kl6sjwe39u4tmxwj5b3zm6hyyy6qikvvpq2i168oyfso42k7wcuat95n84622ayxfgeu11atan9bfy6olxerffum5qcbx65xtgyu6wo4nxhyr6sfa3jht3wun4345qpiyv8532xdtcyxp5j6suwjr9q193isf9575mbr2c8ub8364d1g6wxoqdt215taqslfy5owy7ru1ur6ajfy44yo1px2zk5yu6uv6sqgtgia1zvs989jvsd8wl5d0vldljzu4vrx7mln3o59bxwf825q51x5b8wxj8331625nyfrhu511n2z4j6v1yxyqpo6ul4h7ej33xt5xqfuq1mxjyyclv029r90xqr626jr9mqt4863uq7lyxf1kfqnrxtfj1h9iig3448d1o9v2y8e5256c19yzbw3s03gqbm', best: 'Spain 34 Japan 35 Japan 57 Turkey 28 France 75 Turkey 33 France 47 Spain 38 France 54 France 60 France 81 France 93 France 59 France 79 France 72 France 81 France 74 France 92 France 90 France 88' },
  { name: 'osaki', country: 'Japan', notes: '6meelonph5i7fojqkfa9jm6ns9kblsf9bmchhkg7rccb7hindiqc9ek8cf3jbalh986c9c4pantu6bin5awhmo96g59tsg9am7qthhc9f7f9lewhsle7ogmolan2jci5ixdshqfgcamxt9ykmom8fa7nctjy8m6r6lniz7wa3bnuc95b5t817i6g8gvttrqwjnhplx5e62cda5bxoso3hsnuu5da4jaszl8wkpgjr75ra58albtbh7sj8o6k8lt3f7dgyf4edhnet08qfi69pjcdnak6udvijdr1gr5foaw57pkhwgp37f27ig966377khqj5jvattipox5rr7a3tju85mrsxvid6jfb4qbu1trrosetrshqxjwkrdd56ilsy37lki1fvduqwf51iemlag75t6x8tw8bvpi6qvrmvsdqgchquqsreuotnjwn57xm8slimdqgknqhjnnq1x81qrimvb63n32w3c9vhcifbw6633iq4fg85kkb132pnnp7a6o25vfvlk2ihm6wl73i62ulan5525i5cwkqfhqnfo58kfj44dwsony70fjyfr6lmrtcem8tw3fkdw8tgxxu3sx3u7u7m69d51ktdry67wfe36ukyudq62pwmf8jd36czaxbmhmd136gxfgyullxwqvgyjmwpwf5tr29yv4vh5w2y3mjfk3efl34b5co1w6ei6e5cxd1lw3t293t41d3dr96b117nr933sqkv6xhymdwyqgn1auuiynrgyc05agc32uh4rlrksiyxkishsgkm83eyvduox131x7chj8fmo559jc2s3fxeaopyt0sy1o6j6q42ke5ul7id11otih3ovlidxsur6iu93f34hy4zdsou402lao9cz4cvxrxsozv3flxxcqk39mxcku5y341p1jpi2d7t347fd3w2eyh5icxr0ow0j574s61nbdyl5d411duo92oxj9bytyv4gya2o579wezkyou211j4g8aza9xxrxoozx68hyyhsk3h7xogw3y121q0asp2c3w248l84w1bzj2qewu0ru0m764s61tjcyr6d5118wsc3jyf6dzwyx3ey82p75bxezfysv211l5fehzb9yyjyjnzw59izziwe3n6xqcw2y622m0fuq292x24ak86w1dzm1rcvw0rs0l655rb1ungzq9b4116xte5iyd5gzxyy2ay92q96bvjzeyuv211i5egkzc8yyjydlzw57izznvd4q5wsdv1y922i0cvr292y15dk87w0ezo1ucuw0tq0l756qe2vqhzrdb3114xuf6gyc5hzyyy28y92sc6dvmzbywu221i5cinzf9yygybmzw66jzzowc5r3vtbv1ye22g0dwr272y15fk88w0gzp1udtw0tn0l757ph2wsjzsgb3113xui8fya4izyyy17y82ue6eunzaywu221h6akqzh9yyfx9kyv66jzzqvb5s3utbu1yi12e0dwr262y15hk89w0gzq0vdsv0um0l757ok3wtlzsib3213xvkaey94jzyyy16y83ug6fupzazxu331h79krziayyex8kyv65izzqvb5t2tubu1xm11c0dwr251y15jk89w0hzr0werv0uk0l748nl3xunzskb3213yvlbdx94jyyyy15y83vi6gtqz9zxu331h78lszjayydx7kyv75izzrva6t2subt1xo11b0dwr251y15kk8aw0hzr0werv0vj0l749nm3xuozslb2212yvmcdx84jyyyy14y83vj6htrz9zxt331g88mtzjbyycx7kyu75izzrva6u2rubt1xq11a0dwr241y15kk8aw0hyr0wfrv0vj0l749mn3xupzsmb2212yvnddx84jyyyy14y83wj6hsrz9zxt331g87mtzkbyycx6kyu85izzrva7u1ruat1xr1190dwr241y15lk8aw0hys0wfrv1vi0l749mn3xvpysna2222yvoddx84jyzyy13y93wk6isrz8zyt341g87muzkbyybw6kyu85hzzrva7u1ruat1xr1190dxr241y16lk7ax0hys0wfqv1vi0l73amo3xvqysna2222yvoddx84jyzyy13y93wk6issz8zyt341g87nuzkcyybw6kyu85hzzrva7u1quat1xs1190dxr241y16mk7bx0hys0wfqu1vi0l73amo3xvqysna2222yvoedx84jyzyy13y93wk6issz8zyt341g97nuzkcyybw6kyu85hzzrva8u1quat1xs1190dx', best: 'Italy 33 Spain 53 Japan 66 Turkey 66 Japan 95 Turkey 74 Germany 46 Germany 54 Germany 53 Germany 49 Germany 52 Germany 48 Britain 49 Britain 52 Britain 54 Britain 56 Britain 56 Britain 57 Britain 58 Britain 58' },
  { name: 'balapur', country: 'India', notes: 'mdmehfrnicnmiccgkoen8kcfa8lkgisgbkclkbrafkqohealqekdloh9hjdkefnkgfklkjf6bfhiamlfhngfogj7hloeg9lcjcmbpnkp6n8lbfgan6j3kkipjkeif93khngnudjrp6ow88ffsgper6gocv2jnjgca9dh9ak8hji9o7f44oq96ec5ghsjfite6ir8of79if4k9dvtfngoaqsfskp5qcc82x9o49getnxd6e77w55up7olcgmbicokhznwxl592njiymolbit1nrsxgxca6n9f63bckn2lqnarsntqepormxuvu8n9s4nrobyosew7k5rs7s586ommc2ubxcco88s96ctibim497yfr9maqciefllvs4lcwuns0587fb6h5ib44nrywdtqeo8rqhfnrlmattfpnd44t8jb65a32dgmgtraqw6gqi9jx1pp690qrl54x89rxs2apkn5iledetjiqf9bdciynwxujd7smowp6f8hmaf9qggrip4ub7i3dahl9x7tbqrfl88ffw7ztfdckqx6jvv2vudmw7s2qvqfdf7hdb66masn3tuex77pyghxo4l9xhtmsbm5mesoorx3eeqsgq16akde475f62osnyxbrxaruxvnk9rjpngwe9n5g6pkq682qefsih5nu7qr4djiiov7oqd434mj7byb8vivdeexl2sp48iyu8qs136v5znvyx98nhoixw9jc7wt83t9awnt4wemw14xsv9w2kjwx2o64l9x6xxm351wy57xh4lxxtm2g1ocm9hnnma943d1xq6c7jim9tyi8hmlb7xmplbgb1w7kmnurn9lxxuna1885n4gfohhjtwry8ty6jzettuci9yxcr71k5m7yyw5sjwqgiyugdwtwp7j6n6rsqn9rf14k73lp54cubados6m3ppn1vpms2hf1t5jkroeuhnyumm634ajkha5w89cwxwx2lx56xhdwxav4yyum11f7t9wzu3mrvvhkyuifwwxrbf3o6utnw2wo13o37to367y65ein8q1mxt1vkov1lo0p5fgtp3ujiywhk4424psq77x75hyyyy2ay35xibrxdy5yyqh21g5m8uzs5twuwbnyv8csyytgg3s3urkv2yk12o16tr264y54dhh7t1lyt1wjqu1nl0o7dcro2vllzwij3313vum79y83iyyyy28y44xj9lxiz9yxrb21g5h9uzq5wxox8nyw59qyzsoe3u2uqfu1xi12m08us253y34fjd8u0kyr0wfrv1qj0n88aqn3womzvhg3213wvm8by63izyyy27z53wk8jwkzazxt721i6dcuzn6xxjx7myw57oyzsrc3u2usdt1xj11h0avt252y24gkb8v0jyr0wfrv1si0m869qn3wrmzujf3212xvm9by74jzyyy16z63wk7iumzazxt531i6cguzl8yygx7myw66mzzstc4u2ttct1xl12e0bws252y25hka9w0iyr0werv1ti0m859pn3xsnzukd3212xvmacy74jzyyy15z73wk7itoz9zyt431i7aiuzl8yyfx6lyv66kzzsub5u2stbt1xn12c0cws252y25ik99w0iys0werv1ui0l759on4xtnztmc3212xvnbcy74kyyyy15y83wk7htpz9zyt431i79kuzl9yyex6kyv75jzzsub6u2ruat1xp12b0dws251y25jk8aw0iys0werv1ui0l749no4xuoytmc3212yvncdx74kyyyy14y83wk6hsqz9zyt441i88luzkayydx6kyu75izzsub6u1ruat1xq12a0dws241y15kk8aw0iys0wfqv1vi0l749no4xuoytnb3222yvnddx74kyyyy14y83wk6isrz8zyt341h88muzkayycx6kyu85izzsva7u1ruat1xr1190dwr241y15kk8aw0iys0wfqv1vi0l749mo4xvpytnb2222yvoddx74kyzyy14y93wk6isrz8zyt341h87muzkbyycw6kyu85hzzsva7u1quat1xr1190dxr241y16lk8aw0iys0wfqv1vi0l749mo4xvpysnb2222yvoedx74kyzyy13y93wk6irsz8zyt341h87nuzkbyycw6kyu85hzzsva7u1quat1xs1190dxr241y16lk7bw0iys0wfqv1vi0l73amo4xvqysoa2222yvoedx74kyzyy13y93wk6irsz8zyt341h97nuzkbyybw6kyu85hzzsva8u1quat1xs1190ex', best: 'India 36 Brazil 57 Spain 23 India 37 India 83 India 54 India 90 India 72 Germany 42 Germany 43 Britain 46 Britain 51 Britain 55 Britain 56 Britain 57 Britain 58 Britain 58 Britain 58 Britain 58 Britain 59' },
  { name: 'guzelyali', country: 'Turkey', notes: 'jmfbl7tpfihb9gqmmrqigfcjar5edipeijcopnrlhaelnilrpoodlifknljfgfdfeknlhmpm88adhphmrpnjqm988remjkwlaikgmfihli5pljdbl4q47mq7d9acj8u9g8ifjcs7dkqtcffffeidrghmci05rkrb8dcf95tmfzkgqnmjbqgrbqjfbhupaprt3f48l9gbc9nnejbfl4khbiqfnrx4ulgc55fnfapupvbmjjods5hrh8rmsqdo8fogdmdwpi5fa8ekmxa67il8crnkkvoh23dq55ci7e2o8tpig814ntgroqd9w5juw38je2lfwdl2d9afg2i7hlmw52qnx6m8j1yfiiqdop9adkh7p5empudnoedbq7gqd7r11drd2996c7xih4cldmgkjcm6arl5io84ijvxni4eb69h37i6d37nmhn4k5isaudhmeat24fjtrr6cbrostftgrqkuojhr9iruesk8mivspykc669n7tnfgrlgdox3xucl95jp138scb8fwcqkda7tb929vousrxqw7p5upflxlm2i9jhdupdq35mpxa2xav5r7r4o3o3w8uva238vpv3pplgybuusnte3yo9fi18bd3ibd9brk4ktlhssykgui8xbitxn6nwdhah369cak5274eoow5sr7e3o7b91sg5otn968vam6oj6fqz1ootj5y9k8uwnnto6ukijfvmukebnoo8x5ajw73x8m5fs44jkes35553dckr3oi454s3f58r5wb2rajsmbkmdjpqd6a6thhuw9umaj29raj327ilsys6t7vobpqe5rimslrhofvizwvuhe1dlg7xfljlco1ftdwsk5cbqobf9dqedaprrjtchyg5aapiupwvdehvcysvjylq4mcl4ngokg96n5nb4kfskv3j5x3bpxmntf32awrx3r8tdwlpwtnp73yw9kj145d46k84eoj25u6mhwngrx5jtrcsmr3fv6seg33t98827kqf7rpgvthbpg57b1tjdjv93flw4w1xd2nvu7swxiirbtffuutv4to2uclujsor4mtoqqt84ydap7qfyv7gp5vu2o9hu26wybubqr3r211gx7yzoiixvjqfxmmtrre5np3ltt7yb2w5y1ek7j5c29q99khw4wacgm4nhxi3qs0v38qqf4u2wwbhc03amu9h7kjbt2tvxtegytey69yppxewnqr0138d8fxn8smonnrxwsmnhojkjd81xtir9x932w5fika39y61mnf6u2cxq3urvt1tw0s9eopa3vbnylbi852nujv7ftjgbuywv98wa3ub4swaz4wtmf019bjcqz8cvxnworzu9kjxxetf4k5udjt1yg41o1kpm332y53jjc7x1cys1pevs0su0m84gpf1wctyldc242cxmq6jwgaayyyx64yc3wa5jumzbytm71185abnzcbyylxjryw98cyyjuf6r2wohu1y832l0bro341y23kn77x0bzr1tfuu0vq0n93coc1xmqzpeb3217ysp8gxc8eyyyy35yb2vd4iuoz9yvs410e68jpzecyydxfpyw98czykwc5s1vpcu1yi22g0ivq231y24ll69x0dzr1tetv0vp0m83bng2xrqzqha3225yto9gxb6gyyyy24yb2ve4gtrz9ywt321d67lqzfcyycxbmyv86dzynwb6t1tsdu1yl22c0fwq241y15mk6ax0ezr0ufsv0wn0m83ami2xtqzqj93224yuobfxa5hyyyy23ya3vg4htsz9zxt321e76mrzhdyyax9lyv85ezzowa7t1stcu1yo22b0fwq241y15nk6ax0fzr0vfru0wl0m73alk2xuqzrl92223yvodex95iyyyy13y93vh5htsz9zxt331e86nszidyyax8kyv85fzzpw97t1ruct1xq11a0ewq241y16nj7ax0gzr0vfru0wk0m73alm3xvqzrm92223yvodex94iyzyy13y93vi5istz8zxt331e86nszjdyyaw7jyu85gzzqv97u1ruct1xr1190ewr231y16nj7ax0gzr0vgru0wj0m73aln3yvrzsna2222yvoedx84iyzyy13y93vi5istz8zxt331f86ntzjdyyaw7jyu85gzzqv98u1ruct1xs1190exr231y16nj7bx0hzs0wgru0wj0m73aln3yvrzsna2222yvoedx84iyzyy13y93vj5istz8zyt341f96ntzjdyyaw6jyu85gzzqv98u1qubt1xs1180ex', best: 'Germany 46 Japan 62 Japan 38 Japan 47 Turkey 28 Turkey 78 Turkey 54 Turkey 75 Turkey 96 Turkey 62 Germany 49 Germany 43 Germany 47 Britain 54 Britain 52 Britain 54 Britain 54 Britain 55 Britain 56 Britain 56' },
].map(row => ({ ...row, notes: row.notes.match(/.{115}/g).map(note => [...note].map(sign => parseInt(sign, 36) / 35)), best: row.best.match(/\w+ \d+/g).map(pair => pair.split(' ')) }));
const LETTERS = " '-abcdefghijklmnopqrstuvwxyz", COLS = 20, WIDE = 115;
// what the blocks printed: short names (3 to 6 signs) that are answered wrongly, of 435, when all 20 places are read and when they are packed
const SHORT = 435, WRONG = [327, 241];

const r2 = value => String(Math.round(value * 100) / 100), hex = rgb => `#${rgb.map(v => Math.round(v).toString(16).padStart(2, '0')).join('')}`;
const VIOLET = Array.from({ length: 11 }, (_, i) => hex([245, 242, 255].map((v, k) => lerp(v, [86, 58, 196][k], (i / 10) ** 1.15))));
/** A note as coloured stripes, one for each of its numbers: the darker, the bigger. */
function strip(s, x, y, wide, high, values, { o = 1, line = '#8369e0', thick = 1 } = {}) {
  if (o < 0.01) return;
  const paths = {};
  values.forEach((value, i) => (paths[VIOLET[Math.round(clamp(value) * 10)]] ??= []).push(`M${r2(x + i * wide)} ${r2(y)}h${r2(wide + 0.12)}v${r2(high)}h${r2(-wide - 0.12)}z`));
  s.raw(`<g opacity="${r2(o)}">${Object.entries(paths).map(([colour, d]) => `<path d="${d.join('')}" fill="${colour}"/>`).join('')}<rect x="${r2(x)}" y="${r2(y)}" width="${r2(wide * values.length)}" height="${r2(high)}" fill="none" stroke="${line}" stroke-width="${r2(thick)}"/></g>`);
}

export default {
  title: 'Stop at the last letter',
  alt: 'Four names stand in a table with 20 columns: saint-bonnet-de-mure fills its row, osaki, balapur and guzelyali leave empty places at the end. A reader that has learned to stop at the last letter now goes through all 20 columns. After the last letter of osaki it says Japan with 95 percent, but the empty places write over its note. At the end the three short names have nearly the same note and get the same wrong answer, Britain. Then the letters are counted, 20, 5, 7 and 9, and the rows are packed. Now each note is kept after the last letter, and all four answers are right. Of 435 short names, 327 are answered wrongly without packing and 241 with it.',
  code: `x = pad_sequence(names, batch_first=True)

class PackedReader(Reader):
    def forward(self, x):
        lengths = (x > 0).sum(1)
        packed = pack_padded_sequence(
            self.table(x), lengths.cpu(),
            batch_first=True,
            enforce_sorted=False)
        notes, last = self.rnn(packed)
        return self.out(last[-1])`,
  steps: [
    { name: 'One table', rest: 0.3, lines: [[], [1]], say: 'Names have different lengths. | But in a table all rows are equally long, so short names get empty places at the end.' },
    { name: 'Read to the end', rest: 0.4, lines: [[], [], [], [], []], say: 'This reader has learned to stop at the last letter. | Now we let it read every row to the end. | After the last letter of {osaki~oh-sahki} it says Japan, and that is right. | But it goes on, and each empty place writes over the note. | In the end three names have nearly the same note, and the same wrong answer.' },
    { name: 'Count the letters', rest: 0.3, lines: [[5], [5]], say: 'So we count first. | A letter is a number above zero, and an empty place is zero.' },
    { name: 'Pack', rest: 0.3, lines: [[6, 7], [8], [9]], say: 'Rows and lengths go into one pack, and the empty places fall away. | Each row is a name, | and the names can stand in any order.' },
    { name: 'Read again', rest: 0.4, lines: [[10], [10], [11]], say: 'Now the RNN reads only letters. | When a name is over, its note is kept as it is. | And all four answers are right.' },
    { name: 'What it brings', rest: 0, lines: [[], [], [], []], say: 'Now two readers, one trained without packing and one with it. | Without, 327 of 435 short names are wrong. | With packing it is 241. | Read to the last letter, and no further.' },
  ],
  poster: [1, 4],
  stage(s, T) {
    const X = 20, C = 24, HEAD = 24, Y = 44, tall = T.on(2, 0, 0.6, 0.3) * T.off(4, 0, 0.5), H = lerp(30, 42, tall), NX = 112, NW = 2.26, NY = 218, NP = 48, NH = 30;       // the table above, the notes below
    const t = T.t, at = (step, cue, late = 0) => T.time(step, cue) + late, end = T.off(5, 0, 0.5);

    // ---- which column is being read, in the first reading and in the second
    const first = c => (c < 5 ? at(1, 1, 0.5) + c * 0.36 : at(1, 3, 0.5) + (c - 5) * (at(1, 4) - at(1, 3) - 0.7) / 15), again = c => (c < 5 ? at(4, 0, 0.5) + c * 0.36 : at(4, 1, 0.1) + (c - 5) * (at(4, 2) - at(4, 1) - 0.3) / 15);
    const second = t >= at(2, 0), when = second ? again : first;
    let now = -1; for (let c = 0; c < COLS; c++) if (t >= when(c)) now = c;
    const reading = now >= 0 && (second ? t < again(19) + 0.5 : t < at(1, 4, 0.4));
    const packed = T.on(3, 0, 0.7, 2), numbers = T.on(2, 1, 0.5, 0.3), home = T.on(0, 1, 0.8, 0.4), swap = T.on(3, 2, 0.9, 0.3) * T.off(4, 0, 0.4);

    if (end > 0.01) s.group({ o: end }, () => {
      // ---- the table
      s.text(X, 24, 'x', { mono: true, size: 19, weight: 600, anchor: 'start', o: T.on(0, 1, 0.4, 0.4) });
      s.text(X + COLS * C / 2, HEAD, '20 places in each row', { size: 18, tone: 'soft', o: T.on(0, 1, 0.4, 1) * T.off(1, 0) });
      s.text(X + COLS * C / 2, HEAD, 'it was trained to stop at the green places', { size: 18, tone: 'green', o: T.show([1, 0], [1, 1]) });
      s.text(X + COLS * C / 2, HEAD, 'not packed: it reads all 20 places', { size: 18, tone: 'soft', o: T.on(1, 1) * T.off(2, 0) });
      s.text(X + COLS * C / 2, HEAD, 'packed: it reads letters only', { size: 18, tone: 'soft', o: T.on(4, 0) });
      NAMES.forEach((row, r) => {
        const y = Y + (r + [0, 2, 0, -2][r] * swap) * H, long = row.name.length, loose = [0, 40, 210, 120][r], before = 60 + r * 70;
        for (let c = 0; c < COLS; c++) {
          const letter = c < long, live = reading && c === now && (!second || letter), done = c <= now && !letter && !second && now >= 0;
          const x = lerp(letter ? X + loose + c * C : X + c * C, X + c * C, home), yy = lerp(letter ? before : y, y, home), o = letter ? T.on(0, 0, 0.3, 0.1 + r * 0.35) : T.on(0, 1, 0.3, 1 + (c - long) * 0.05) * (1 - packed);
          if (o < 0.01) continue;
          const shade = live ? FILL.amber[0] : letter ? FILL.blue[0] : done ? '#ffe4dd' : '#ffffff', edge = live ? FILL.amber[1] : letter ? FILL.blue[1] : done ? '#eba696' : '#c3cce6';
          s.raw(`<rect x="${r2(x)}" y="${r2(yy)}" width="${C}" height="${r2(H)}" fill="${shade}" stroke="${edge}" stroke-width="1.2" opacity="${r2(o)}"/>`);
          if (letter) { s.text(x + C / 2, yy + H / 2, row.name[c], { mono: true, size: 18, weight: 500, o: o * (1 - numbers * T.off(4, 0, 0.3)) }); s.text(x + C / 2, yy + H / 2, LETTERS.indexOf(row.name[c]) + 1, { size: 16, o: o * numbers * T.off(4, 0, 0.3) }); }
          else s.text(x + C / 2, yy + H / 2, '0', { size: 16, tone: 'soft', o });
        }
        // the end of a name, where its note should be taken
        const over = second ? T.on(4, 0, 0.01) > 0 && t >= again(long - 1) : false;
        if (over) s.raw(`<rect x="${X + (long - 1) * C}" y="${y}" width="${C}" height="${r2(H)}" fill="none" stroke="${FILL.green[1]}" stroke-width="3.5"/>`);
        const taught = T.show([1, 0], [1, 1]);
        if (taught > 0.01) s.raw(`<rect x="${X + (long - 1) * C}" y="${y}" width="${C}" height="${r2(H)}" fill="none" stroke="${FILL.green[1]}" stroke-width="3.5" opacity="${r2(taught)}"/>`);
        // how many letters: they are counted from the left
        const count = clamp((t - at(2, 1, 1.9)) / 1.4) * COLS, seen = Math.min(long, Math.floor(count));
        s.box(X + COLS * C + 8, y + 2 + (H - 30) / 2, 40, 26, { fill: 'amber', label: seen, size: 18, weight: 600, o: T.on(2, 1, 0.3, 1.8) });
        if (count > 0 && count < COLS && Math.floor(count) < COLS) s.raw(`<rect x="${X + Math.floor(count) * C}" y="${y}" width="${C}" height="${r2(H)}" fill="none" stroke="${FILL.amber[1]}" stroke-width="3"/>`);
      });
      s.text(548, 24, 'lengths', { mono: true, size: 18, weight: 600, anchor: 'end', o: T.on(2, 1, 0.3, 1.6) });

      // one row is one name
      const framed = T.show([3, 1], [3, 2], 0.3);
      s.box(X - 3, Y - 3 + H, COLS * C + 6, H + 6, { fill: 'none', lit: framed, o: framed }); s.text(X + 5 * C + 16, Y + 1.5 * H, 'one row is one name', { size: 19, weight: 600, anchor: 'start', o: framed });

      // ---- what "x > 0" asks, and what the pack leaves out
      const ask = T.on(2, 1, 0.4, 0.4) * T.off(3, 0, 0.4), left = T.on(3, 0, 0.5, 2.2) * T.off(4, 0, 0.3);
      [[60, '18', true, 'a letter counts'], [320, '0', false, 'an empty place doesn’t']].forEach(([x, value, good, said], i) => {
        const o = ask * T.on(2, 1, 0.4, 0.4 + i * 1.5);
        s.box(x, 276, 44, 44, { fill: good ? 'blue' : 'white', label: value, size: 22, weight: 600, radius: 0, o }); s.text(x + 82, 298, '> 0', { mono: true, size: 22, weight: 600, o }); s.mark(x + 130, 298, good, { o }); s.text(x + (good ? 72 : 76), 350, said, { size: 19, tone: 'soft', o });
      });
      s.text(150, 290, '80', { size: 46, weight: 700, tone: 'soft', o: left }); s.text(150, 336, 'places', { size: 20, tone: 'soft', o: left }); s.strike({ x: 118, y: 270, w: 64, h: 42 }, { o: left, p: T.on(3, 0, 0.4, 2.6) });
      s.arrow([[222, 300], [322, 300]], { o: left, p: T.on(3, 0, 0.4, 2.8), width: 3 }); s.text(400, 290, '41', { size: 46, weight: 700, tone: 'blue', o: left * T.on(3, 0, 0.4, 3) }); s.text(400, 336, 'left to read', { size: 20, tone: 'soft', o: left * T.on(3, 0, 0.4, 3) });

      // ---- the notes
      const panel = second ? T.on(4, 0, 0.4) : T.on(1, 1, 0.4) * T.off(2, 0, 0.3);
      if (panel > 0.01) {
        s.text(NX, NY - 20, second && T.on(4, 2) > 0.5 ? 'last[-1]' : 'the notes', { mono: second && T.on(4, 2) > 0.5, size: 18, weight: second && T.on(4, 2) > 0.5 ? 600 : 400, tone: second && T.on(4, 2) > 0.5 ? 'ink' : 'soft', anchor: 'start', o: panel });
        s.text(420, NY - 20, 'it says', { size: 18, tone: 'soft', anchor: 'start', o: second ? T.on(4, 2) : panel * T.on(1, 2, 0.4, 1.4) });
        NAMES.forEach((row, r) => {
          const y = NY + r * NP, long = row.name.length, c = second ? Math.min(now, long - 1) : now, same = !second && r > 0 ? T.on(1, 4, 0.4) : 0, dim = !second && r === 0 ? lerp(1, 0.35, T.on(1, 4, 0.4)) : 1;
          s.text(NX - 10, y + NH / 2, row.short ?? row.name, { mono: true, size: 17, anchor: 'end', o: panel * dim });
          if (c < 0) { s.raw(`<rect x="${NX}" y="${y}" width="${r2(NW * WIDE)}" height="${NH}" fill="#fafbff" stroke="#d3dbf2" opacity="${r2(panel)}"/>`); return; }
          const p = clamp((t - when(c)) / 0.16), old = c > 0 ? row.notes[c - 1] : row.notes[c].map(() => 0.02), values = row.notes[c].map((v, i) => lerp(old[i], v, p));
          const kept = second && now >= long - 1;
          strip(s, NX, y, NW, NH, values, { o: panel * dim, line: kept ? FILL.green[1] : same > 0.5 ? FILL.coral[1] : '#8369e0', thick: kept ? 3.5 : 1 + 2 * same });
          // what the last layer would say now
          const says = second ? T.on(4, 2, 0.4, 0.4 + r * 0.25) : now >= long - 1 ? panel * dim * T.on(1, 2, 0.4, 1.6) : 0, [country, share] = row.best[c], good = country === row.country;
          s.mark(NX + NW * WIDE + 26, y + NH / 2, good, { o: says });
          s.text(420, y + NH / 2, country, { size: 19, weight: 600, tone: good ? 'green' : 'coral', anchor: 'start', o: says }); s.text(550, y + NH / 2, `${share}%`, { size: 18, anchor: 'end', o: says });
        });
      }
    });

    // ---- what it brings: every short name of the test is a square
    if (end < 0.99) {
      const D = 8.2, there = T.on(5, 0, 0.5, 0.6), grid = (x, wrong, title, said, judged) => {
        const bad = [], good = [];
        for (let i = 0; i < SHORT; i++) (i < wrong ? bad : good).push(`M${r2(x + (i % 29) * D)} ${r2(84 + Math.floor(i / 29) * D)}h${D - 1.4}v${D - 1.4}h${1.4 - D}z`);
        s.raw(`<g opacity="${r2(there)}"><path d="${good.join('')}${bad.join('')}" fill="${FILL.grey[0]}"/><g opacity="${r2(judged)}"><path d="${good.join('')}" fill="${FILL.green[0]}"/><path d="${bad.join('')}" fill="${FILL.coral[1]}"/></g></g>`);
        s.text(x, 34, title, { size: 20, weight: 600, anchor: 'start', o: there }); s.text(x, 60, said, { size: 18, tone: 'soft', anchor: 'start', o: there });
        s.text(x, 236, wrong, { size: 30, weight: 700, tone: 'coral', anchor: 'start', o: judged }); s.text(x + 58, 238, 'wrong', { size: 20, tone: 'coral', anchor: 'start', o: judged });
      };
      grid(22, WRONG[0], 'Trained without packing', 'it reads all 20 places', T.on(5, 1, 0.5, 0.4)); grid(302, WRONG[1], 'Trained with packing', 'it reads letters only', T.on(5, 2, 0.5, 0.2));
      s.text(280, 284, 'each square is one of 435 names with 3 to 6 letters', { size: 18, tone: 'soft', o: T.on(5, 0, 0.5, 1.2) });
      const stop = T.on(5, 3, 0.4);
      for (let c = 0; c < 14; c++) { const letter = c < 5; s.box(72 + c * 30 + (letter ? 0 : 14), 346, 30, 38, { fill: letter ? 'blue' : 'white', label: letter ? 'osaki'[c] : '0', mono: letter, size: letter ? 21 : 18, tone: letter ? 'ink' : 'soft', radius: 0, o: stop * (letter ? 1 : 0.4) }); }
      s.raw(`<path d="M229 334v62" stroke="${FILL.green[1]}" stroke-width="6" stroke-linecap="round" opacity="${r2(T.on(5, 3, 0.4, 0.6))}"/>`);
    }
  },
};
