"""P1 second-detector pilot (docs/research/meta/readiness/p1-second-tflite-plan-2026-12-23.md, stage 1).
OWL-ViT B/32 image side -> TFLite. Outputs of the graph: raw box deltas, class embeddings, logit shift, raw logit scale.
The text match, box bias and sigmoid stay in float outside the graph, as the text match does in the YOLO-World files.
Gate A: float TFLite AP within 0.5 of PyTorch. Gate B: static INT8 with MER ranges from 8 images keeps >= 50% of float AP.
Rungs (cumulative): base, tanh GELU, box head in float, LayerNorm in float. Stops at the first rung that passes.
Images: LVIS minival all_ids[3400:3600] for scoring; 8 train2017 images outside every study draw for calibration. CPU only."""
import collections, hashlib, json, os, pathlib, random, subprocess, sys, time, traceback
os.environ["USE_TF"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
CFG = json.loads(r'''{"tag": "pilot", "smoke": false, "n_eval": 200, "n_cal": 8, "ev1000_sha1": "91b2d145d8c6cfe8aad87b1b68e5fa4865fd9741", "study_cal_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 128, 384, 1397, 2148, 2154, 2429, 2570, 3125, 3348, 3412, 3613, 3685, 4719, 5005, 5123, 5860, 6749, 7643, 8234, 8339, 8431, 8639, 8836, 9286, 9760, 10249, 10303, 10646, 10714, 10716, 10867, 11292, 11302, 11358, 11576, 11812, 12014, 12313, 12440, 12754, 12833, 13132, 14306, 14359, 14428, 15566, 15862, 16082, 16629, 17345, 17352, 17484, 17870, 18127, 18292, 18723, 18864, 19918, 20044, 20420, 21215, 21269, 21676, 21830, 22924, 22983, 23004, 23201, 23696, 24038, 24371, 24386, 24458, 24554, 24980, 25162, 25293, 25516, 25812, 26323, 26578, 27163, 27216, 27319, 27365, 27591, 28072, 28209, 28230, 28650, 28758, 28764, 28870, 29146, 29312, 29727, 29793, 29956, 30281, 30299, 30437, 30645, 31112, 31729, 32375, 32523, 32832, 33731, 33799, 33820, 34121, 34180, 34437, 34930, 34972, 35318, 35552, 36124, 36569, 36614, 36953, 37549, 37671, 38572, 39082, 39120, 40069, 40351, 41377, 41630, 41913, 41950, 42161, 42260, 42406, 42469, 42479, 42960, 43724, 43813, 43921, 44160, 45558, 45626, 46230, 46981, 47396, 47724, 47942, 48663, 48749, 49301, 50431, 50817, 50972, 51324, 51379, 51990, 52948, 53102, 53236, 53464, 53640, 53665, 53729, 53825, 54345, 54374, 54399, 54515, 54678, 54837, 55683, 56455, 56509, 56868, 56971, 57185, 57427, 57859, 58070, 58099, 58239, 58472, 58714, 58797, 58930, 59000, 59229, 59993, 60532, 60622, 60992, 61602, 62225, 62399, 62689, 62691, 63147, 64283, 64314, 64730, 64859, 65358, 65394, 65530, 66325, 67018, 67482, 67558, 67697, 68147, 68620, 68771, 68878, 69572, 69750, 69968, 70014, 70288, 70477, 70685, 70735, 71310, 71601, 72050, 72075, 72428, 72905, 73197, 73668, 75415, 75698, 75747, 75857, 76009, 76026, 76257, 76648, 76988, 77400, 77516, 77680, 78425, 79172, 79274, 79465, 79513, 79653, 79722, 80519, 80690, 80927, 81102, 82212, 82662, 82836, 82873, 83527, 84168, 84171, 85855, 85867, 85933, 86001, 86011, 86117, 86121, 86840, 86861, 87027, 87443, 87761, 87880, 89208, 89515, 89870, 89915, 89930, 90125, 90238, 90245, 90331, 90678, 91517, 91667, 91708, 92216, 92342, 92575, 92649, 93403, 93419, 93554, 94261, 94388, 94608, 94702, 94817, 95025, 95124, 95185, 95736, 95924, 96157, 96475, 96573, 97094, 97334, 97502, 97712, 97748, 97808, 97809, 98003, 98283, 98476, 98760, 98922, 99030, 99393, 99425, 100159, 100187, 100558, 100959, 101074, 101157, 101752, 101985, 102073, 102754, 102837, 103017, 103042, 108228, 108243, 108282, 108314, 108316, 108425, 108695, 109051, 109060, 109895, 110123, 110298, 110573, 110693, 110769, 111376, 111409, 111812, 112706, 112807, 113123, 113244, 114225, 114250, 114363, 115374, 115511, 115719, 116272, 116570, 117407, 117743, 118239, 118777, 119114, 119449, 119710, 120181, 120613, 120780, 120826, 120874, 121445, 121534, 121570, 121731, 121779, 121817, 121879, 121954, 122560, 122709, 123142, 123172, 123914, 124614, 124737, 125230, 125262, 125693, 126678, 126798, 127304, 127330, 127832, 128072, 128468, 128515, 128649, 129004, 129041, 129415, 129586, 129821, 129852, 130011, 130269, 130733, 132037, 132223, 132527, 132574, 132670, 132719, 133167, 133227, 133650, 133995, 134199, 134362, 134937, 135664, 135822, 136533, 136539, 136653, 136700, 136970, 137004, 137029, 137265, 137321, 137859, 138589, 138730, 139151, 139590, 139686, 139945, 140067, 140768, 142208, 142318, 142562, 142574, 142698, 143129, 143348, 143499, 143559, 143612, 143933, 145502, 145722, 145921, 146099, 146786, 147101, 147132, 147236, 147698, 147762, 148193, 149196, 149884, 149923, 150089, 150342, 150772, 150867, 150888, 151074, 151095, 151570, 152060, 152208, 152429, 152582, 154168, 154254, 154337, 154878, 155029, 155244, 155448, 155746, 156609, 157172, 157516, 157708, 158058, 158225, 158726, 158887, 158899, 159133, 159421, 159582, 159608, 159888, 159957, 160025, 160031, 160337, 160938, 160941, 161011, 161019, 161234, 161242, 161244, 161720, 161757, 161865, 162204, 162257, 162682, 163025, 163283, 163479, 163827, 163828, 164146, 164310, 164552, 164564, 164594, 165064, 165162, 165862, 167248, 167337, 167553, 167853, 168097, 168291, 168361, 168472, 168754, 168858, 169134, 170101, 170267, 170640, 170780, 170850, 171255, 171595, 172197, 172233, 172366, 172377, 172615, 172673, 173519, 174274, 174351, 174363, 174412, 174888, 175651, 176732, 176761, 176828, 176923, 177472, 178222, 178410, 178577, 179331, 179519, 180085, 180923, 181371, 181422, 181756, 181799, 183015, 183611, 183670, 184135, 184138, 184313, 184614, 184673, 185197, 185448, 186099, 186177, 187156, 187611, 187729, 187797, 187868, 188236, 188380, 188520, 188624, 189005, 189391, 190015, 190293, 190487, 190595, 190872, 191101, 191149, 191188, 191505, 191666, 191893, 192656, 192669, 192806, 192927, 192953, 193049, 193271, 193631, 194089, 194462, 194527, 194532, 195768, 195812, 195840, 195952, 196248, 196377, 196721, 196799, 197503, 197681, 198352, 198406, 198532, 198704, 198786, 199131, 199133, 199339, 199432, 199487, 199946, 200870, 201436, 201736, 202099, 202298, 202373, 202507, 202835, 202944, 203132, 203455, 203492, 203541, 203621, 203671, 203867, 204244, 204779, 204802, 205089, 205238, 205274, 205486, 205791, 205940, 206717, 206751, 207486, 207491, 207775, 207875, 208288, 208690, 208806, 209335, 209382, 210480, 210522, 211161, 211283, 211449, 212027, 212451, 213536, 213674, 214252, 215493, 215522, 215776, 216279, 216763, 216820, 217594, 218284, 218717, 219013, 219264, 219591, 219910, 220371, 220449, 221536, 221725, 221785, 221932, 222127, 222970, 223020, 223114, 223836, 224230, 224379, 224677, 224759, 224961, 225228, 225579, 225867, 226751, 227502, 227508, 227651, 228442, 229001, 229233, 229312, 229500, 229678, 229832, 230091, 230109, 230179, 230864, 231341, 231691, 231837, 232550, 232723, 233517, 233848, 234316, 234633, 234811, 235063, 235168, 235213, 235529, 235759, 235813, 235916, 236141, 236148, 236224, 236985, 237192, 237286, 237767, 238488, 238709, 239005, 239144, 239260, 239457, 239885, 239959, 240057, 240129, 240695, 240698, 241037, 241211, 241364, 241762, 241797, 242007, 242291, 243331, 243491, 243574, 243861, 244540, 244836, 244931, 245550, 246248, 246880, 246988, 247065, 247126, 247160, 247515, 248270, 248836, 249111, 250051, 252086, 252093, 253382, 253444, 253556, 253615, 253748, 253915, 254228, 254930, 255969, 256082, 256154, 256189, 256945, 256950, 258108, 258182, 258222, 258266, 258925, 259477, 260359, 260740, 260969, 260994, 261050, 261051, 261761, 262006, 262093, 262987, 264423, 264769, 265115, 265646, 266001, 266021, 266026, 266207, 266579, 266922, 267175, 267314, 267540, 267709, 267794, 267871, 268547, 268725, 269045, 269098, 269282, 269380, 270179, 270229, 270799, 271546, 271712, 271789, 272603, 273102, 273354, 274399, 274449, 275532, 275758, 275898, 275976, 276514, 276545, 276711, 276854, 277003, 277346, 277961, 278469, 278714, 278760, 278822, 279058, 280123, 280370, 281133, 281158, 281262, 281573, 281835, 282206, 283186, 283753, 285433, 285661, 285705, 285961, 286823, 287062, 287565, 287804, 288599, 288713, 288813, 288890, 289895, 289919, 290047, 290144, 290563, 291019, 291182, 291214, 292090, 292287, 292464, 292791, 292864, 292993, 293011, 293121, 293142, 293833, 294305, 294499, 294853, 295410, 295433, 296067, 296106, 296110, 296244, 296252, 296540, 296698, 296758, 297204, 297440, 297632, 297933, 298310, 298316, 298913, 299349, 299850, 299933, 300267, 300322, 300470, 300471, 301029, 301317, 301591, 301971, 302236, 302399, 302470, 302662, 302842, 303218, 303361, 303735, 303964, 304000, 304355, 304601, 304684, 304706, 305480, 305921, 306108, 306186, 307033, 307371, 307497, 307668, 308160, 308599, 308739, 309662, 310104, 310457, 310669, 311149, 311377, 311974, 312167, 312298, 312316, 313134, 313244, 313260, 313648, 313984, 314044, 314074, 314082, 314135, 314257, 314414, 314996, 315156, 316238, 316377, 316677, 316694, 317521, 317730, 318333, 318365, 318462, 318529, 318754, 318783, 318813, 319522, 319712, 319938, 320194, 320374, 320403, 320816, 321494, 321794, 321806, 321991, 322029, 322407, 322443, 322887, 323000, 324225, 324995, 325089, 325517, 325682, 326209, 326284, 326293, 326442, 327450, 328210, 329462, 330050, 330449, 331162, 331492, 331549, 332205, 332322, 332362, 332782, 333415, 333517, 333664, 333899, 334098, 334187, 334321, 334416, 334580, 334883, 335758, 335784, 335839, 336372, 336465, 336563, 337164, 337517, 337663, 337780, 338276, 338439, 338741, 338878, 338924, 339453, 340209, 340412, 340441, 340561, 340844, 340893, 340941, 341118, 341529, 341809, 341856, 342220, 342469, 343213, 343774, 343821, 343880, 344385, 344399, 345145, 345329, 345399, 345702, 345993, 346334, 346407, 347139, 347228, 347438, 347819, 348826, 349153, 349208, 349338, 349521, 349737, 349817, 350234, 350386, 350578, 350668, 350960, 351157, 351183, 351473, 351483, 351667, 351710, 352011, 352120, 352549, 352938, 353306, 353489, 353624, 353901, 354221, 354391, 355537, 355697, 355851, 356201, 357254, 357512, 357572, 357696, 357759, 357837, 358198, 358211, 358222, 358297, 358841, 359234, 359290, 359303, 359589, 359775, 360760, 360870, 361382, 361397, 361460, 361643, 361659, 362312, 363114, 363986, 364157, 364244, 364665, 364867, 365187, 365329, 365358, 365530, 365707, 366268, 366529, 366661, 366706, 366753, 367452, 367552, 367700, 368311, 369309, 369504, 369511, 369589, 369633, 369701, 369805, 370038, 370258, 371132, 372147, 372458, 372868, 372971, 373439, 373753, 373970, 374253, 374337, 375504, 375637, 375915, 376090, 376677, 377595, 378089, 378467, 378586, 378778, 379180, 379517, 379580, 379781, 379955, 380163, 380661, 380734, 381400, 381682, 381766, 381890, 382400, 382683, 382751, 383404, 383902, 383985, 384099, 384679, 385152, 385856, 386267, 386426, 386553, 386648, 386884, 386984, 387083, 387105, 387480, 387796, 387919, 388149, 388410, 388922, 389031, 389772, 390326, 390685, 390935, 390966, 391637, 391842, 392575, 392585, 392642, 393072, 393254, 393325, 394019, 394598, 394623, 394880, 395171, 396030, 396157, 396194, 396868, 396941, 397101, 397619, 397734, 398126, 398142, 398433, 398648, 398924, 399220, 399250, 399284, 399540, 399885, 399968, 399984, 399998, 400410, 400606, 400953, 401288, 401428, 401484, 401550, 401854, 401946, 402662, 403132, 403407, 404684, 405271, 405327, 405461, 406177, 406205, 406792, 407289, 407372, 407477, 407548, 408029, 408163, 408289, 408333, 408373, 408736, 409603, 409623, 410056, 410398, 410493, 410781, 411666, 411815, 412301, 412664, 412681, 413070, 413346, 413466, 413543, 413776, 413929, 414113, 415048, 416157, 416356, 416648, 416656, 416843, 416924, 417315, 418141, 418949, 419081, 420124, 420298, 420573, 420594, 421564, 421588, 421623, 421661, 421676, 421744, 422100, 422310, 422389, 422502, 422656, 422894, 422897, 423770, 424192, 424431, 424668, 424788, 424871, 425175, 425805, 425822, 426205, 426538, 426663, 426762, 427118, 427180, 427362, 427396, 427733, 428565, 428881, 429415, 429540, 429620, 430192, 430215, 430230, 430302, 430621, 430670, 431047, 431115, 431378, 431516, 431671, 431715, 431897, 432373, 432623, 432755, 432967, 433168, 433278, 433657, 433907, 434027, 434179, 435109, 435519, 435777, 436387, 436559, 436838, 436901, 437588, 437817, 438709, 439479, 439932, 440037, 440244, 440246, 440286, 440359, 440486, 440514, 440610, 440840, 440899, 440937, 440938, 441147, 441385, 441751, 441814, 441929, 442069, 442659, 442732, 442861, 443397, 444152, 444336, 444764, 444799, 445167, 445216, 445643, 446152, 446832, 446931, 446958, 447020, 448176, 448278, 448613, 448871, 450223, 450455, 451008, 451095, 451550, 451761, 451944, 452031, 452220, 452348, 453421, 453565, 453704, 453883, 454205, 454637, 454690, 455424, 455735, 455881, 456064, 456285, 456323, 456917, 457519, 457555, 457871, 457943, 457962, 458198, 458568, 458617, 458861, 458925, 459093, 459502, 459643, 460125, 460343, 460430, 460514, 460666, 460885, 461098, 461524, 461688, 462527, 462968, 464140, 464366, 464443, 464725, 465017, 465351, 465556, 465963, 465973, 466396, 466624, 467063, 467126, 467265, 467469, 467502, 467758, 467799, 468280, 469667, 469754, 470333, 470378, 471837, 471992, 472485, 472506, 472831, 472842, 473103, 473403, 473475, 473499, 473673, 473705, 473745, 473773, 473935, 474202, 474402, 474642, 474693, 475245, 475275, 475988, 476465, 476735, 476874, 477005, 478056, 478198, 478240, 478368, 478528, 478783, 479780, 479855, 479903, 480403, 480820, 481607, 482128, 482841, 483288, 483381, 483476, 483928, 484028, 484434, 484531, 484832, 484948, 485367, 485649, 485798, 485897, 486139, 486503, 487392, 487450, 487632, 487770, 488316, 488697, 488746, 488812, 488894, 488980, 489072, 489099, 489617, 489829, 490264, 490491, 490643, 490646, 491204, 491904, 492178, 492411, 492583, 493066, 493212, 493952, 493953, 494297, 494568, 494676, 494991, 495171, 495456, 495665, 496064, 496290, 496832, 496939, 496959, 497076, 497267, 497388, 497393, 497907, 497953, 498072, 498443, 498601, 498641, 499166, 499339, 499951, 500492, 501634, 501652, 501718, 501814, 502395, 502816, 503155, 503207, 503383, 504280, 505043, 505924, 505949, 506296, 506621, 507148, 507351, 507668, 507996, 508678, 509270, 509416, 509518, 509534, 509712, 510493, 511294, 511345, 511432, 511438, 512022, 512838, 513351, 513389, 513451, 513796, 514171, 514440, 514984, 515098, 515309, 515390, 515590, 516071, 516263, 516505, 516668, 516906, 517113, 517341, 517399, 517410, 517468, 517764, 517998, 518365, 518495, 518555, 518844, 518954, 519135, 520041, 520094, 520154, 520430, 520663, 521004, 521025, 521094, 522856, 523543, 524187, 524406, 524459, 524866, 525285, 526033, 526204, 526663, 528305, 529050, 529910, 530047, 531172, 531378, 531591, 531784, 532155, 532304, 532403, 532787, 532809, 533013, 533743, 533800, 533825, 534168, 534297, 534687, 535179, 535322, 535325, 535403, 535519, 535626, 535770, 535852, 536237, 536760, 537037, 537152, 537620, 538231, 538380, 538828, 538977, 539180, 539675, 539808, 540103, 540348, 540473, 540723, 541229, 541587, 541591, 541746, 542248, 542510, 542681, 542720, 542969, 543171, 545163, 545663, 545731, 546130, 546232, 546261, 546782, 546981, 547730, 547790, 548538, 549399, 549499, 549996, 550157, 550834, 551194, 551907, 552197, 552467, 552563, 553083, 553150, 553371, 553633, 554046, 554102, 554455, 554625, 555211, 555606, 555668, 556424, 556817, 556871, 558128, 558645, 558741, 559006, 559040, 559113, 559511, 559773, 560009, 560262, 560270, 560372, 560391, 560660, 561196, 561302, 561565, 561620, 561624, 561635, 562123, 562737, 562804, 562863, 563447, 563628, 563858, 564118, 564120, 564513, 564735, 564865, 564884, 564982, 565447, 565834, 565886, 566012, 566308, 566993, 567717, 568041, 568396, 568963, 569096, 569294, 569310, 570483, 570601, 570620, 571199, 571774, 571895, 571989, 572165, 572279, 572282, 572289, 572935, 573525, 573725, 573726, 573815, 573825, 574074, 574203, 574696, 575029, 575293, 575496, 575594, 575938, 576218, 576598, 576667, 577091, 577246, 577385, 577926, 577934, 579382, 579891, 580813, 580829, 581042, 581362, 581670]}''')
W = pathlib.Path("/kaggle/temp/w"); W.mkdir(parents=True, exist_ok=True); os.chdir("/kaggle/temp")
OUT = pathlib.Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True)
report = {"tag": CFG["tag"], "n_eval": CFG["n_eval"], "n_cal": CFG["n_cal"]}
T0 = time.time()


def save():
    report["wall_s"] = round(time.time() - T0, 1)
    (OUT / f"owlvit_pilot_{CFG['tag']}.json").write_text(json.dumps(report, indent=1, default=str))


def step(name, fn):
    t0 = time.time()
    try:
        r = fn()
    except BaseException as e:  # noqa: BLE001
        r = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:1500]}", "trace": traceback.format_exc().splitlines()[-8:]}
    if isinstance(r, dict): r["step_s"] = round(time.time() - t0, 1)
    report[name] = r; save(); print(name, json.dumps(r, default=str)[:1800], flush=True)
    return r


for _ in range(3):
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lvis", "onnx", "onnxsim", "onnxruntime", "onnx2tf", "tensorflow", "tf_keras",
                       "onnx_graphsurgeon", "sng4onnx", "ai-edge-litert", "transformers", "pillow"], check=False).returncode == 0: break
import numpy as np
for _a, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _a): setattr(np, _a, _t)
import torch
from PIL import Image

COMMON = r'''
import numpy as np, torch, torchvision
from PIL import Image
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32); STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def prep(im, mode, size=768):
    """squash: resize to the square, as the released processor; pad: grey padding bottom/right to a square first, as the original code."""
    w, h = im.size
    if mode == "pad":
        s = max(w, h); c = Image.new("RGB", (s, s), (128, 128, 128)); c.paste(im, (0, 0)); im = c; sx = sy = s
    else:
        sx, sy = w, h
    x = (np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
    return x, (sx, sy, w, h)


def arrange(ys, mp):
    """ys: raw output list; mp: for each of box, emb, shift, scale -> [index, transposed]"""
    r = []
    for i, tr in mp:
        y = np.asarray(ys[i], np.float32); y = y[0] if y.ndim == 3 else y
        r.append(y.T if tr else y)
    return r


def dets(box, emb, shift, scale, P, geo, img_id, cat_ids):
    sx, sy, w, h = geo
    e = emb / (np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-6)
    sc = np.where(scale > 0, scale, np.expm1(np.minimum(scale, 0))) + 1
    logit = (e @ P["txt"].T + shift) * sc
    prob = 1 / (1 + np.exp(-logit))
    b = 1 / (1 + np.exp(-(box + P["bias"])))
    xyxy_all = np.stack([(b[:, 0] - b[:, 2] / 2) * sx, (b[:, 1] - b[:, 3] / 2) * sy, (b[:, 0] + b[:, 2] / 2) * sx, (b[:, 1] + b[:, 3] / 2) * sy], 1)
    xyxy_all[:, 0::2] = xyxy_all[:, 0::2].clip(0, w); xyxy_all[:, 1::2] = xyxy_all[:, 1::2].clip(0, h)
    a, c = np.nonzero(prob > 0.001); s = prob[a, c]; top = np.argsort(-s)[:3000]; a, c, s = a[top], c[top], s[top]
    xy = xyxy_all[a]
    keep = torchvision.ops.batched_nms(torch.tensor(xy, dtype=torch.float32), torch.tensor(s, dtype=torch.float32), torch.tensor(c), 0.7)[:300]
    return [{"image_id": int(img_id), "category_id": int(cat_ids[int(c[k])]), "score": float(s[k]),
             "bbox": [float(xy[k][0]), float(xy[k][1]), float(xy[k][2] - xy[k][0]), float(xy[k][3] - xy[k][1])]} for k in keep.tolist()]
'''
pathlib.Path("/kaggle/working/common.py").write_text(COMMON)
INFER = r'''
import json, sys, subprocess
if sys.argv[1] != "child":
    tfl, jobs, out = sys.argv[1:4]
    ps = [subprocess.Popen([sys.executable, __file__, "child", tfl, jobs, f"{out}.part{k}", str(k)]) for k in range(4)]
    rc = [p.wait() for p in ps]
    if any(rc): print("rc", rc); sys.exit(1)
    json.dump(sum((json.load(open(f"{out}.part{k}")) for k in range(4)), []), open(out, "w")); sys.exit(0)
sys.path.insert(0, "/kaggle/working")
from common import *
torch.set_num_threads(1)
from ai_edge_litert.interpreter import Interpreter, OpResolverType
_, _, tfl, jobs, out, k0 = sys.argv; k0 = int(k0)
J = json.load(open(jobs)); P = dict(np.load(J["params"]))
it = Interpreter(model_path=tfl, num_threads=1, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); it.allocate_tensors()
inp, outs = it.get_input_details()[0], it.get_output_details(); nchw = int(inp["shape"][1]) == 3
res = []
for k, (i, p) in enumerate(zip(J["ids"], J["paths"])):
    if k % 4 != k0: continue
    x, geo = prep(Image.open(p).convert("RGB"), J["mode"])
    it.set_tensor(inp["index"], (x.transpose(2, 0, 1) if nchw else x)[None]); it.invoke()
    res += dets(*arrange([it.get_tensor(o["index"]) for o in outs], J["map"]), P, geo, i, J["cat_ids"])
json.dump(res, open(out, "w"))
'''
pathlib.Path("/kaggle/working/infer.py").write_text(INFER)
sys.path.insert(0, "/kaggle/working")
import common

base = pathlib.Path("/kaggle/input")
ANN = next(p for p in base.rglob("lvis_v1_val.json") if p.is_file())
CROOT = next(base.rglob("instances_val2017.json")).parent.parent
VAL, TRAIN = CROOT / "val2017", CROOT / "train2017"
from lvis import LVIS, LVISEval, LVISResults
gt = LVIS(str(ANN)); cat_ids = sorted(gt.get_cat_ids()); names = [gt.cats[c]["name"].replace("_", " ") for c in cat_ids]
have = {int(p.stem) for p in VAL.glob("*.jpg")}
all_ids = [i for i in sorted(gt.get_img_ids()) if i in have]
assert hashlib.sha1(json.dumps(all_ids[:1000]).encode()).hexdigest() == CFG["ev1000_sha1"]
EV = all_ids[3400:3400 + CFG["n_eval"]]; assert len(EV) == CFG["n_eval"]
used = set(CFG["study_cal_ids"]) | set(gt.get_img_ids())
pool = [i for i in sorted(int(p.stem) for p in TRAIN.glob("*.jpg")) if i not in used]
CAL = sorted(random.Random(20261223).sample(pool, 8))[:CFG["n_cal"]]
sha = lambda v: hashlib.sha1(json.dumps(v).encode()).hexdigest()
report["ids"] = {"eval_sha1": sha(EV), "eval_overlap_first1000": len(set(EV) & set(all_ids[:1000])), "cal": CAL, "pool": len(pool)}
import importlib.metadata as md
report["versions"] = {p: md.version(p) for p in ("tensorflow", "ai-edge-litert", "torch", "transformers", "onnx2tf", "onnx", "numpy")}
report["cpu"] = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?"); report["ncpu"] = os.cpu_count()
save()

from transformers import AutoTokenizer, OwlViTForObjectDetection
MID = "google/owlvit-base-patch32"
for _try in range(5):
    try:
        model = OwlViTForObjectDetection.from_pretrained(MID, attn_implementation="eager").eval(); tok = AutoTokenizer.from_pretrained(MID); break
    except BaseException as e:  # noqa: BLE001
        print("load retry", _try, repr(e)[:300], flush=True); time.sleep(20)
with torch.no_grad():
    te = []
    for i in range(0, len(names), 100):
        t = tok([f"a photo of a {n}" for n in names[i:i + 100]], padding="max_length", max_length=16, truncation=True, return_tensors="pt")
        f = model.owlvit.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
        te.append(f.pooler_output if hasattr(f, "pooler_output") else f)
    TXT = torch.cat(te).float(); TXT = TXT / (TXT.norm(dim=-1, keepdim=True) + 1e-6)


class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        fm = self.m.image_embedder(pixel_values=x)[0]; f = fm.reshape(1, 576, 768); c = self.m.class_head
        return self.m.box_head(f), c.dense0(f), c.logit_shift(f), c.logit_scale(f)


wrap = Wrap(model).eval()


def tin(i, mode):
    x, geo = common.prep(Image.open(path(i)).convert("RGB"), mode)
    return x[None], geo


def path(i): return VAL / f"{i:012d}.jpg" if i in have else TRAIN / f"{i:012d}.jpg"


def torch_out(x):
    with torch.no_grad(): return [o[0].numpy() for o in wrap(torch.from_numpy(x.transpose(0, 3, 1, 2)).contiguous())]


# box bias from the model itself: predicted box = sigmoid(box_head + bias)
def find_bias():
    x, _ = tin(EV[0], "squash"); xt = torch.from_numpy(x.transpose(0, 3, 1, 2)).contiguous()
    with torch.no_grad():
        fm = model.image_embedder(pixel_values=xt)[0]; f = fm.reshape(1, 576, 768)
        pb = model.box_predictor(f, fm); lg = model.class_predictor(f, TXT[None], None)[0]
        try: bias = model.compute_box_bias(24, 24)
        except TypeError: bias = model.compute_box_bias(fm)
        bias = bias.reshape(576, 4)
        o = torch_out(x)
        e1 = float((torch.sigmoid(torch.from_numpy(o[0]) + bias) - pb[0]).abs().max())
        e = o[1] / (np.linalg.norm(o[1], axis=-1, keepdims=True) + 1e-6); s = o[3]; s = np.where(s > 0, s, np.expm1(np.minimum(s, 0))) + 1
        e2 = float(np.abs((e @ TXT.numpy().T + o[2]) * s - lg[0].numpy()).max())
    np.savez(W / "params.npz", txt=TXT.numpy(), bias=bias.numpy().astype(np.float32))
    assert e1 < 1e-4 and e2 < 2e-2, (e1, e2)
    return {"ok": True, "max_box_diff_vs_model": e1, "max_logit_diff_vs_model": e2}


def lvis_eval(d):
    e = LVISEval(gt, LVISResults(gt, d, max_dets=300), "bbox"); e.params.img_ids = EV; e.params.max_dets = 300; e.run()
    r = {k: round(100 * float(v), 3) for k, v in e.get_results().items() if k.startswith("AP")}
    r["n_dets"] = len(d); r["n_images_with_dets"] = len({x["image_id"] for x in d}); return r


def torch_eval(mode):
    P = dict(np.load(W / "params.npz")); d = []
    for i in EV:
        x, geo = tin(i, mode); d += common.dets(*torch_out(x), P, geo, i, cat_ids)
    return lvis_eval(d)


import onnx
from onnx import TensorProto, helper
import tensorflow as tf
from tensorflow.lite.python import convert as tfconvert
from tensorflow.lite.python.optimize import calibrator as _cal
from tensorflow.lite.python import schema_py_generated as sch
from tensorflow.lite.tools import flatbuffer_utils as fu
OPN = {v: k for k, v in sch.BuiltinOperator.__dict__.items() if isinstance(v, int)}
nm = lambda t: t.name.decode() if isinstance(t.name, bytes) else t.name


def tanh_gelu(src, dst):
    m = onnx.load(src)
    m.graph.initializer.extend([helper.make_tensor("erf_a", TensorProto.FLOAT, [], [1.1283791671]), helper.make_tensor("erf_b", TensorProto.FLOAT, [], [0.100905])])
    new, k = [], 0
    for n in m.graph.node:
        if n.op_type != "Erf": new.append(n); continue
        z, o = n.input[0], n.output[0]; t = [f"erf{k}_{s}" for s in "abcd"]; k += 1
        new += [helper.make_node("Mul", [z, z], [t[0]]), helper.make_node("Mul", [t[0], "erf_b"], [t[1]]), helper.make_node("Add", [t[1], "erf_a"], [t[2]]),
                helper.make_node("Mul", [t[2], z], [t[3]]), helper.make_node("Tanh", [t[3]], [o])]
    del m.graph.node[:]; m.graph.node.extend(new); onnx.save(m, dst); return k


def export_onnx():
    from onnxsim import simplify
    p = str(W / "erf.onnx")
    torch.onnx.export(wrap, torch.zeros(1, 3, 768, 768), p, opset_version=13, input_names=["images"], output_names=["box", "emb", "shift", "scale"], dynamo=False)
    mm, _ = simplify(onnx.load(p)); onnx.save(mm, p)
    k = tanh_gelu(p, str(W / "tanh.onnx"))
    return {"ok": True, "ops": dict(collections.Counter(n.op_type for n in mm.graph.node)), "erf_nodes": k}


MODE, GR = {}, {}


def ops_summary(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob)); g = m.subgraphs[0]; al = collections.Counter(); fl = collections.Counter()
    for o in g.operators:
        c = m.operatorCodes[o.opcodeIndex]; n = OPN.get(max(c.builtinCode, c.deprecatedBuiltinCode), "?"); al[n] += 1
        if any(g.tensors[i].type == sch.TensorType.FLOAT32 for i in o.outputs) and n != "DEQUANTIZE": fl[n] += 1
    return {"ops": dict(al), "float_ops": dict(fl)}


def build_float(kind):
    d = W / f"tf_{kind}"
    r = subprocess.run(["onnx2tf", "-i", str(W / f"{kind}.onnx"), "-o", str(d), "-tb", "tf_converter"], capture_output=True, text=True, check=False)
    pb = sorted(d.rglob("saved_model.pb"))
    if not pb: return {"ok": False, "tail": (r.stdout + r.stderr).splitlines()[-15:]}
    c = tf.lite.TFLiteConverter.from_saved_model(str(pb[0].parent)); blob = c.convert()
    f = W / f"{kind}_float.tflite"; f.write_bytes(blob)
    # output order and layout, found by comparing with PyTorch on one image; the same order holds for every file from this SavedModel
    x, _ = tin(EV[0], MODE["m"]); ref = torch_out(x); ys = run_one(blob, x); mp, err = [], []
    for a in ref:
        best = None
        for i, y in enumerate(ys):
            y = y[0] if y.ndim == 3 else y
            for tr in (False, True):
                z = y.T if tr else y
                if z.shape == a.shape:
                    e = float(np.abs(z - a).max())
                    if best is None or e < best[0]: best = (e, i, tr)
        assert best, ("no output matches", a.shape, [y.shape for y in ys])
        mp.append([best[1], best[2]]); err.append(best[0])
    assert len({i for i, _ in mp}) == 4, mp
    GR[kind] = {"sm": str(pb[0].parent), "map": mp}
    return {"ok": True, "map": mp, "max_abs_diff_vs_torch": err, "size_MB": len(blob) / 1e6, **ops_summary(blob)}


def run_one(blob, x):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    it = Interpreter(model_content=blob, num_threads=4, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES); it.allocate_tensors()
    i = it.get_input_details()[0]; it.set_tensor(i["index"], x.transpose(0, 3, 1, 2) if int(i["shape"][1]) == 3 else x); it.invoke()
    return [it.get_tensor(o["index"]) for o in it.get_output_details()]


def tfl_eval(f, kind):
    J = {"ids": EV, "paths": [str(path(i)) for i in EV], "cat_ids": cat_ids, "mode": MODE["m"], "map": GR[kind]["map"], "params": str(W / "params.npz")}
    (W / "jobs.json").write_text(json.dumps(J)); out = W / "dets.json"; out.unlink(missing_ok=True); t0 = time.time()
    r = subprocess.run([sys.executable, "-I", "/kaggle/working/infer.py", str(f), str(W / "jobs.json"), str(out)], capture_output=True, text=True)
    if not out.exists(): return {"ok": False, "error": (r.stdout + r.stderr)[-1500:]}
    s = round(time.time() - t0, 1); d = json.load(open(out)); return {"ok": True, **lvis_eval(d), "infer_s": s, "s_per_image_4_workers": round(s / len(EV), 3)}


def tstats(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob))
    return {nm(t): (float(t.quantization.min[0]), float(t.quantization.max[0])) for t in m.subgraphs[0].tensors
            if t.quantization is not None and t.quantization.min is not None and len(t.quantization.min)}


def conv(kind):
    c = tf.lite.TFLiteConverter.from_saved_model(GR[kind]["sm"])
    nchw = c._input_shapes[0][1] == 3 if getattr(c, "_input_shapes", None) else False

    def rep():
        for i in CAL: yield [tin(i, MODE["m"])[0]]
    c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    return c


def scales(blob):
    m = fu.convert_bytearray_to_object(bytearray(blob))
    return [(int(t.type), tuple(np.round(np.asarray(t.quantization.scale, np.float64), 12).tolist()) if t.quantization is not None and t.quantization.scale is not None else ()) for t in m.subgraphs[0].tensors]


def calibrate(kind):
    c = conv(kind); cap = {}; orig = c._quantize

    def hook(result, *a, **k): cap["r"] = result; return orig(result, *a, **k)
    c._quantize = hook; c._experimental_calibrate_only = True; cal = c.convert(); per = []; t0 = time.time()
    for i in CAL:
        x = tin(i, MODE["m"])[0]
        per.append(tstats(_cal.Calibrator(_cal.add_intermediate_tensors(cap["r"]) if hasattr(_cal, "add_intermediate_tensors") else cap["r"]).calibrate(lambda x=x: iter([[x]]))))
    g = {n: (min(p[n][0] for p in per), max(p[n][1] for p in per)) for n in per[0]}
    mer = {n: (min(float(np.mean([p[n][0] for p in per])), 0.0), max(float(np.mean([p[n][1] for p in per])), 0.0)) for n in g}
    cs = tstats(cal); GR[kind].update(cal=cal, glob=g, mer=mer)
    r = {"ok": True, "n_tensors": len(g), "per_image_max_equals_converter": bool(all(np.allclose(cs[n], g[n]) for n in g if n in cs)), "per_image_s": round((time.time() - t0) / len(CAL), 2)}
    std = conv(kind).convert(); r["minmax_requant_equals_standard_conversion"] = scales(std) == scales(requant(kind, g, set()))
    (OUT / f"ranges_{kind}.json").write_text(json.dumps({"glob": g, "mer": mer, "cal": CAL}))
    return r


def float_ops(kind, box, ln):
    """indices of operators to keep in float, found from the graph structure"""
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"])); g = m.subgraphs[0]; ops = g.operators
    typ = [OPN.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?") for o in ops]
    prod = {t: k for k, o in enumerate(ops) for t in o.outputs}
    const = lambda t: t >= 0 and t not in prod and t not in list(g.inputs)
    keep = set()

    def anc(t):
        s, st = set(), [t]
        while st:
            k = prod.get(st.pop())
            if k is not None and k not in s: s.add(k); st += [int(i) for i in ops[k].inputs]
        return s
    if box:
        o = [int(t) for t in g.outputs]; bi = GR[kind]["map"][0][0]
        keep |= anc(o[bi]) - set().union(*[anc(t) for j, t in enumerate(o) if j != bi])
    if ln:
        L = {k for k, t in enumerate(typ) if t in ("SQUARED_DIFFERENCE", "MEAN", "RSQRT", "SQRT", "DIV", "SUB", "POW")}
        src = lambda k: {prod[t] for t in ops[k].inputs if t in prod}
        L |= {k for k, t in enumerate(typ) if t == "MUL" and any(typ[j] in ("RSQRT", "SQRT") for j in src(k))}          # x * rsqrt(var)
        L |= {k for k, t in enumerate(typ) if t == "MUL" and src(k) & L and any(const(i) for i in ops[k].inputs)}       # gamma
        L |= {k for k, t in enumerate(typ) if t == "ADD" and src(k) & L and any(const(i) for i in ops[k].inputs)}       # beta and epsilon
        L |= {k for k, t in enumerate(typ) if t in ("SQRT", "RSQRT")}
        keep |= L
    return {nm(g.tensors[ops[k].outputs[0]]) for k in keep}, dict(collections.Counter(typ[k] for k in keep))


def requant(kind, rng, deny):
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"]))
    for t in m.subgraphs[0].tensors:
        if nm(t) in rng and t.quantization is not None:
            t.quantization.min = np.array([rng[nm(t)][0]], np.float32); t.quantization.max = np.array([rng[nm(t)][1]], np.float32)
    kw = {"denylisted_nodes": sorted(deny)} if deny else {}
    return bytes(tfconvert.mlir_quantize(bytes(fu.convert_object_to_bytearray(m)), False, input_data_type=tf.float32, output_data_type=tf.float32, **kw))


def rung(kind, box, ln):
    deny, types = float_ops(kind, box, ln); blob = requant(kind, GR[kind]["mer"], deny)
    f = W / "int8.tflite"; f.write_bytes(blob); r = {"asked_float": types, "size_MB": len(blob) / 1e6, **ops_summary(blob)}
    if deny and not r["float_ops"]: r["note"] = "float request had no effect"
    e = collections.defaultdict(list)
    for i in EV[:4]:                       # how close each output is to PyTorch
        x, _ = tin(i, MODE["m"])
        for n, a, b in zip(("box", "emb", "shift", "scale"), torch_out(x), common.arrange(run_one(blob, x), GR[kind]["map"])):
            e[n].append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    r["cosine_vs_torch"] = {k: round(float(np.mean(v)), 4) for k, v in e.items()}
    ev = tfl_eval(f, kind); r.update(ev)
    if ev.get("ok"): r["keeps"] = round(ev["AP"] / max(FL[kind], 1e-9), 4); r["gate_B"] = r["keeps"] >= 0.5
    return r


PART = "full"
# ---- second detector for the engine check: docs/phases/p1-engine-second-detector.md
SMOKE = PART == "smoke"; SRC = next(p for p in base.rglob("calibrated_tanh.tflite")).parent; PY = "/kaggle/temp/py312/bin/python"; LIBS = pathlib.Path("/kaggle/temp/l")
MODE["m"] = "squash"; kind = "tanh"; RF = {tuple(j["cal"]): j for j in (json.loads(q.read_text()) for q in base.rglob("ranges_tanh.json"))}; R0 = next(j for c, j in RF.items() if len(c) == 8); report["range_files"] = [len(c) for c in RF]
GR[kind] = {"cal": (SRC / "calibrated_tanh.tflite").read_bytes(), "map": json.loads((SRC / "map.json").read_text()), "mer": R0["mer"]}
report["part"] = PART; report["cal_ids"] = R0["cal"]; assert R0["cal"] == CAL
SEL = all_ids[3400:3408] if SMOKE else all_ids[3400:3440]; TEST = all_ids[:8] if SMOKE else all_ids[:100]; assert not set(SEL) & set(TEST)
step("bias_and_tail_check", find_bias)
INFER2 = INFER.replace("from ai_edge_litert.interpreter import Interpreter, OpResolverType", "import os; sys.path.insert(0, os.environ['LRT_DIR'])\nfrom ai_edge_litert.interpreter import Interpreter, OpResolverType\nimport ai_edge_litert, hashlib; assert ai_edge_litert.__file__.startswith(os.environ['LRT_DIR']); HS = hashlib.sha1()") \
    .replace("experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES", "experimental_op_resolver_type={'XNN': OpResolverType.AUTO, 'OPT': OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES}[os.environ['KERN']]") \
    .replace("it.invoke()\n", "it.invoke(); [HS.update(it.get_tensor(o['index']).tobytes()) for o in outs]\n").replace("json.dump(res, open(out, \"w\"))\n", "json.dump({'d': res, 'sha': HS.hexdigest(), 'parts': sum(o['op_name'] == 'DELEGATE' for o in it._get_ops_details())}, open(out, \"w\"))\n") \
    .replace("json.dump(sum((json.load(open(f\"{out}.part{k}\")) for k in range(4)), []), open(out, \"w\"))", "json.dump([json.load(open(f\"{out}.part{k}\")) for k in range(4)], open(out, \"w\"))")
assert all(s in INFER2 for s in ("LRT_DIR", "KERN", "HS.update", "'parts'", "json.dump([json.load"))
pathlib.Path("/kaggle/working/infer2.py").write_text(INFER2)


def env312():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True); u = [sys.executable, "-m", "uv"]
    subprocess.run([*u, "venv", "-q", "--python", "3.12", "/kaggle/temp/py312"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "torch==2.11.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run([*u, "pip", "install", "-q", "--python", PY, "numpy==2.1.3", "pillow", "flatbuffers", "absl-py"], check=True)
    for v in ("1.4.0", "2.1.1", "2.1.2", "2.1.3", "2.3.0"): subprocess.run([*u, "pip", "install", "-q", "--python", PY, "--no-deps", "--target", str(LIBS / v), f"ai-edge-litert=={v}"], check=True)
    return {"ok": True}


def score(d, ids):
    if not d: return {"AP": 0.0, "n_dets": 0}
    e = LVISEval(gt, LVISResults(gt, d, max_dets=300), "bbox"); e.params.img_ids = ids; e.params.max_dets = 300; e.run(); return {**{k: round(100 * float(v), 2) for k, v in e.get_results().items() if k in ("AP", "AP50", "APr", "APc", "APf")}, "n_dets": len(d)}


def ev(name, ver, kern, ids, tag):
    import gzip
    for q in W.glob("d2.json*"): q.unlink()                                          # never score files left by an earlier run
    J = {"ids": ids, "paths": [str(path(i)) for i in ids], "cat_ids": cat_ids, "mode": "squash", "map": GR[kind]["map"], "params": str(W / "params.npz")}; (W / "j2.json").write_text(json.dumps(J)); out = W / "d2.json"; t0 = time.time()
    r = subprocess.run([PY, "/kaggle/working/infer2.py", str(OUT / f"{name}.tflite") if name != "float" else str(W / "float.tflite"), str(W / "j2.json"), str(out)], capture_output=True, text=True, env={**os.environ, "LRT_DIR": str(LIBS / ver), "KERN": kern})
    if not out.exists(): return {"ok": False, "error": (r.stdout + r.stderr)[-1500:]}
    p = json.loads(out.read_text()); d = sum((x["d"] for x in p), []); json.dump([[x["image_id"], x["category_id"], [round(z, 2) for z in x["bbox"]], round(x["score"], 4)] for x in d], gzip.open(OUT / f"dets_{tag}_{name}_{ver}_{kern}.json.gz", "wt"))
    return {"ok": True, **score(d, ids), "raw_sha": hashlib.sha1("".join(x["sha"] for x in p).encode()).hexdigest()[:12], "xnnpack_parts": p[0]["parts"], "s_per_image_4_workers": round((time.time() - t0) / len(ids), 2)}


def build():
    m = fu.convert_bytearray_to_object(bytearray(GR[kind]["cal"])); g = m.subgraphs[0]; assert set(tstats(GR[kind]["cal"])) == set(GR[kind]["mer"]), "range names differ from the graph";  ops = [(OPN.get(max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode), "?"), nm(g.tensors[o.outputs[0]])) for o in g.operators]; allo = {n for _, n in ops}; r = {"ok": True}
    for f, keep in (("float", ()), ("A", ("CONV_2D", "FULLY_CONNECTED", "BATCH_MATMUL")), ("B", ("FULLY_CONNECTED", "BATCH_MATMUL")), ("C", ("BATCH_MATMUL",)), ("D", ("FULLY_CONNECTED",))):
        blob = requant(kind, GR[kind]["mer"], allo - {n for t, n in ops if t in keep}); (W / "float.tflite" if f == "float" else OUT / f"{f}.tflite").write_bytes(blob)
        q = fu.convert_bytearray_to_object(bytearray(blob)); h = q.subgraphs[0]; z = [(int(h.tensors[o.inputs[1]].type), int(h.tensors[o.inputs[1]].quantization.zeroPoint[0]) if h.tensors[o.inputs[1]].type == 9 else None) for o in h.operators if max(q.operatorCodes[o.opcodeIndex].builtinCode, q.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode) == sch.BuiltinOperator.BATCH_MATMUL]
        r[f] = {"MB": round(len(blob) / 1e6, 1), "sha1": hashlib.sha1(blob).hexdigest(), "bmm_int8": sum(t == 9 for t, _ in z), "bmm_int8_nonzero_second_zero_point": sum(bool(v) for t, v in z if t == 9), "float_ops": ops_summary(blob)["float_ops"]}
    return r


step("env312", env312); step("build", build)
fl = step("sel_float", lambda: ev("float", "2.3.0", "OPT", SEL, "sel"))["AP"]; pick = None
for f in "ABC":
    r = step(f"sel_{f}", lambda: ev(f, "2.3.0", "OPT", SEL, "sel"))
    if r.get("ok") and r["AP"] >= 0.5 * fl: pick = f; break
if SMOKE and not pick: pick = "C"
report["picked"] = pick; save(); print("PICKED", pick, flush=True)
if pick:
    PLAN = [(pick, "2.3.0", "OPT"), (pick, "2.1.2", "XNN"), (pick, "2.3.0", "XNN"), ("D", "2.3.0", "OPT"), ("D", "2.1.2", "XNN"), ("D", "2.3.0", "XNN"), (pick, "2.1.1", "XNN"), (pick, "2.1.3", "XNN"), (pick, "1.4.0", "XNN"), ("float", "2.3.0", "OPT")]
    for f, v, k in PLAN: step(f"test|{f}|{v}|{k}", lambda: ev(f, v, k, TEST, "test"))
for f in "ABC":
    if f != pick: (OUT / f"{f}.tflite").unlink(missing_ok=True)
print("DONE", report["wall_s"])
