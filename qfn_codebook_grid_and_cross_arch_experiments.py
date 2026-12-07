"""Deterministic CPU verification of QFN Tracks 36 and 37. Python 3.10+.

The ROMs and the launch manifest are fixtures from the b175b9e5 audit. The
dispatch slice is ordinary aligned dense M1/M512, N12288/K5120, with prepared
per-block scales, workspace, immediate ROCm and captured CUDA policies.
Instruction ledgers and rational resource models have explicit cost boundaries.
"""

import hashlib
import math
import operator
import random
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


# Native literal ksigns_iq2xs, in increasing address order.
KSIGNS = bytes.fromhex("""
008182038405068788090a8b0c8d8e0f901112931495961718999a1b9c1d1e9f
a02122a324a5a62728a9aa2bac2d2eaf30b1b233b43536b7b8393abb3cbdbe3f
c04142c344c5c64748c9ca4bcc4d4ecf50d1d253d45556d7d8595adb5cddde5f
60e1e263e46566e7e8696aeb6cedee6ff07172f374f5f67778f9fa7bfc7d7eff
""")

# Six wide grids from MI50UnpackAmortizationAndSlab and the independent
# 2-bit IQ1 ROM from CodebookGridVQOpt. Losslessly compressed little-endian
# bytes keep this verifier standalone. Hashes cover the uncompressed bytes.
ROM_IMAGES = {
    "IQ3_S": ("bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f", """
78da45958b8ac530084409222222feffdfee19ed722943da34f535a37def3d030e0accbb0d030e12f477c04081089e93
2d506080f171c840b30f0c4309e633a8cb417ec60dd4e724c0000bf640e2d4705ac0e79cebeb02f30512a08139fbaea0
fc25f0e4190c30820d053cac029759e097043c9e032399000d32d92ff6c134ef86b373c986e51b60249dc083a4937d60
5f111461aa8a4ea4a0415014cb22a6e2087bcddeb07299357659a3f984757a19509629269c7bd02082e762bfaea07674
587ec5b52b9f1598afd89445e91a6999d2c1bde15e6e0d934b84dd116dad9504e6dc07fb711b22ca45d6706e8e345d05
0610a4257011996e01aab86ff6e68ca98264b151eae2b00d2031e2e33961b4791edea23a2a89e5dc0b83c4c233c26889
a3d8ad0b4c19875d80908d59ee8b7b6f626a7cb066f35d6f0230bb1552e4046715acc9338921d6159bad3ac4a21838f1
29cb5cab4a9ef7004949549211a1ae24bc4e06a2dfa173050b755e9f7045cbdbece59d67ac958a49fa2a81e757584ce4
b2af13b80068dc27aed8e8da0790a0e75c03e840a99b2cf68b1421118ebe3944c415de7d24a1a46d169d2270240f69c9
3d8d53238513150d4422f8a489b2f0c93a6aa8c657af32299c57b1b6d42eb2a9b85fc30581a1d90dce966931c41bbb60
ed5a2f6837c2d8568a9150d436fd138cba14d98694609bd14a84a6255128edb9869602c5862ed2a5794f606fd583fbad
4428b2f52ce171109f7469713f0a27578ca8668b66b25474506724d0844273f82aaac24af499152d03c34aa7599e90d1
1af1ccb286ce7690686a8800d440b59f2a040964933b3ad4f69a5c8cce6dc50d468cab854a11ab218a7b204986a630d2
413229f544dc808226e4cffdf84e29359192914a45b84a42c43bc4140a9fe488016e6d7227d6a8d148de9b02a8f3a293
01863f2699cdb205c7c4a3694bf4db993b8e7710628d373c63acfb0caa6155c0d274b655ba582ab5a25a4e8d1cbe322e
a4ba45d6149fb712404d815d64c41b0ea8acd8641a004a81ad2c222d4d2029934527a946af785302a673d0a3486a3e6e
bbf1df7b3122e9e646c91a192b7014d0aa26565a1735e51cc5407a68aa914ccb01e5e36df28ec8006162b15a53ff6533
80f8ab7c433eefd7b8c39e7ae977b3435fbf89f5a021c50788055a8cc035d65d7f99d1f46e8d0f8d077540fd379c1418
2b366ac25f064a25255f2af143f9f881d0bbdb350ae10fd93031cd
"""),
    "IQ3_XXS": ("46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d", """
78da4593310e433108431746464646464666ee7fac3e932ff54756d23401631c33b30005dccd12acbfcd009eccfc996b
d6c01909743880875bc7bb18c0cbadfa1f44a380fb0b18c0332cc1026f66d01b1779819206e860bd49e8622aab62ee82
4b71be38df9c6ff2826eeb1cab19eeaf151890b5e6b3c7381f7d51161dd1b86248e305be90579c18eb5391116f2156ba
ada14d4b56fb8a8f4f00cff42930ac61d1c01a447b81411cdf667f088148f584923afe243cd124d5c44b8afe975854a1
77628a81865227a116a0f989aceb7ed19fe0fad09a4604323de2aabefc35a14067212340f50d3a5acdbe3abbec6da065
74bd62ed2a7f45ab9568963dec7dcd8baf811a4592012a8dcd531b0a2404fb04d347a3686bb14727ae930de3ce6e98f9
a446226a268618b9e194ab4e668005a08b4516b3c4958461c00496e03709baa0c3116f9c344585dae933154e2a3920e4
82d46c34ec33182e1d211c3adcf663ff84a2740d1c04e1c2c684dd92a3db53a61c54dd13b3c2c86a33a04606f0d1a04f
fc0e14bc0a47ec749166bda26dafc37a0d90599ea10cfd1a0343789de1e546251333bd5808ac04b349524899ba57acd7
86179164f607c4a863f9
"""),
    "IQ2_S": ("e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88", """
78da85996176e4300883fffa0a3a03f7bf5f1b9b0f2366d2eebe3cb6db496283908467adf327324afe1f91514bf681c8
a8f01b22a3e40fd0ca07e48322e3efc7ecc19151f2176985bd30322a7c0191f1f72e5b9096be2eecf7c7735fe4cf79b1
e0c8f8dcd53710199f65f60d69c5d78d45c6e7e37da35ab20d4746852740ca4444febc322123319151cab8e26ba2b89e
87f5c469e96b029ff444a6a52734323edbed097eb6d113fd3cee3cc7131feb245e3df96c8e97b58244c69d9d56a0bdda
56a8c8b8dfd20a171977d95a2123a396acb09171a7bf153a32ee34b7a50180c8a87040ecb49c75e75622ef0b030cb5e1
024091514b06a8c8b897d300b65fa79378b5d401bcc8b83fd68018192507a6567c0568649412b0913f2f7d0530a5a3d6
5c0a07b6e400971ce85a72c02733ec54fdd100609edc720192d53715f9f2d6281bdd71fa22a1a7de40917157b9355464
dcd98ccc5ee46e2377d91a6fff36b2ad2279aa417d366464dcb06d0dbae1d81a74c32512269170b0c60df556da0b6b0d
ad256bec58610d1ea3d19fbb7b2b2e232fd51e96b1a80aac8045c642cac55d82a0149213860cfda018745e2289d55105
8a2e752cabd6251cc9894799a549404044724222a7fc85a022e3a1994b5891f1d0c92530ee240591f1d0c025b6c878da
fb121d6f9c8407a44f3b5e02646510212b24f560929a1ed8df1d4c823cb0bd3b8330d9e11b61d26270223d4c46562727
48a4112b4d01c192c1d5375d8bbbc41b194f1a2f1193f949c85000b79e34dc0a4dc2a662ab7121bddd899cdc7241ec54
7a123c14c4d2217c1031891f84bc09005b873341d2140490f5260c0fbf75e4d19aa166369a70b0572e90ba7a93c62dc9
4e5443f2159830641715344a562b299a40074c61a223a6403d2a749e177f0ad593dc2e58480250428be8b8d545b75ce0
1536c83ed275d1a153f00025a098c277d4e70a60a400d2e15308e9f5c2e2724144e2aa2596be0a2496ea4d284b83f2ef
5968a46f8d94982ea4f989dad2f9244c04b5879ab96d824b4f615a10fbbaee1b2ff93681864ca6509fe477c176670d45
500298720a3acc39853d76db5e81c78a5ea19709be365caff01735ad66461b334f6370937c7e80b94b1a773ae27447f7
0e6015e3701fb1a37c2c650c65e828834145e56324bd55cab1dce494110109f2f10ef129c5594e8a905a1917905464e0
e356191a8a4531486625cbc7a292065a4f3ec6a0e2734c41755558f1b1a2a84e3e3614f2e5e34029eb345474086c0bbb
caed7b192db90dafadd161d23060323b5cd24817c9ed6d1934b98d2d83061ae476b3a02ab793a565729b589d2fb78395
e3e5b6ae5a79b95dc39e951194dbae328430cbb057d34e955194dba39230b9fd29a692db9ae2ec692ca981dc7ed423a6
e1dc6adf9cd39b018521e5325f4b9ac6542ecfad0536d0b6ba76674626e5f2588c8c47c243e0e4a6c1057b43eea6bcdd
138217230cf3cbe5a5525ec5c945cae5e0e3a421697cd2f7aba14671e43459a55e4e7393d64a6be534565cb29c96260d
d596e4f452a66d1a781411f380b590d34091f5f2b62d9258de8e055a40266fab4a062f91b7475d734090c3f7635090c3
ac5a690e0e725854ee1e81eb8384bc7c6549e56529e8c8d35d9e6c0e1eb09c3c3db5e73990c8b7f33198801af96b8b3a
e6c022fff5c7e0c23fe600135b913f07199c1137624179c01c7478e01c78ce30734d392ffa6f00daaef6bc3ffa40c402
979d7edf01895667e1cc346c600e4e6c082e6263ef03959fcc61524800a24c22e6c04562de062fed2d7d1dc09a6bcd84
b4c18cc4321290e039a891f0b7818d42bc0d6e58548a04a556354ec755214b69d2da70ef4e5d1bf4b6978de3497ac197
7ffdc2d72d350802042883a530ab1592977d5d518322dc0060c02a35e19a00422101124a89b95a7e9c5e40a3b400aec4
cb8fb50b88901c80a4e9b90a5c59e423e77750a543f378b6800ca502e852f0d41000befa48de00bfba64b60600b234c2
f263bd6a0c349f06292ecc25b2b73b28fb09326a4a43a176345649446e95467b1bac239b8ae2cf415ba7db3e06ee42cd
b263836adcda6dae924990862ec793666193601b170f871e0ef423e53002c03131be2d1fcf8a20de0679265188839541
2073d007736f03ff241aa419c299837fdadf22a2b703009862f52f2daffdaa4c4260f3a000427b3b3038870197f0fe3b
408008219b389bdfb4d889711e30c44965cdb83ad5ace13b57512702498b750001c1f2ad2d7456df52e6971010ef3ca8
28281d6628737a5219f73b498e1c563f258a3c25e2e679ba71ff09c1bf1d781ca4c5bdb2ac25259986a82f5feb8ceabc
5e6784c91ead23acfa98afb62d2d3f967f7e0081c88ec4
"""),
    "IQ2_XS": ("06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de", """
78da7557d195e43008fb750baa41fdf73713903038f1eecb719b496c1092f0ac953f5404e60d2a62613c404570be4045
602e80a505b41015ff8f8d85a908cc8db0f8b92115ff4f8d04b03012f9bf3612822e2746c5e7a99e28159f747ae254c4
e26721547c5eeb8561e1bb40529fabd04bc1be9e873b0058f804024b401c803cdb7740feff900d93d593f1220d302a46
150dc0d8fd03482a068c0d582c0c807900edad6e401b0b5f061e0b9f0d70ca6723903b57435cd2d9908746bd31748310
94a846b937cec917150dcad9c8e80a3794afc6f2643a99eb6634f4b7c6ab8415650c457010e1bf0d753f22868a519880
93306e16300984c1c64d24970a4c6261746b138c243aa56e843374c024a07f4f22face8b90454444a4a2df74cabc1295
83b06ea5b9690e388393c8cec8c5c4629dd891ce26b833bf12bd081eb5c47a6c959ec4e72900c48bf951138253210a21
84473ef469c230759df2eadc2bb77d0bc7485f8593acad0e5c05c48cc014927f4f41b993a7b0407e0a2c118a37232201
292630317a2e0e017613e6368b685a7ececccc020d856ab2518f5358ee0af24fbdc5cdc435878b874109dc95638edf62
f0297c23843916a12d8bf1a73140ee8939c65e46e19b9863a694731a08e618781909c4e6ecc856dc692c54c4b4d7321a
a3816973a55c6781695b95dbdd90a6d25f068521f7476b5dc64909addd0d0c5366af090ba8774899b04c60d596e81926
dd43ecbabf1acd4a1998f4a9d45f46480e07bb192326cc0576aebc0d92e70940c831d550ce781a27e636c9d72c638bb2
1b2bab4aea6fa2fd6765839013ac19317ce8c9e16263469a843c54f550f57c2c743570e54e9f5ed20435dd9bb1876785
95e868108c2f97a00dbec89cda8d0a908c03f659364c3f12a4c8b9727603723e3d33bf66f86b450d0a17760e0c1f4e5c
f06d70d8596d8e7ab100b2027819301b401c038763f0b0f6eaaebb013e079336aece6ff7d0312387cf1e5c52640a2d67
6f204cf7b406d94aca398b7c7ad504f1a8d330b1097abc2c7f92514ca1902b42dc06a30a62d9a76c32cba9d3463123f7
de03d44c2f87b18c532b49d0bc1f4b5031d9298b63302e289662474970e943d38e6b8ffc46ab6a2d395bac36d48ab15a
3b419b6cab48c0f364bdbf6aa1092492cc9c4319ee443fdcb32da1895e57a29f47d13c72116df0ebb13a91f9e707efe6
3ebe
"""),
    "IQ2_XXS": ("05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54", """
78da85555b92e4200cfbe50a3a83ee7fbf192cc9982cb5d3d5291262fc9064672dfde815b837e8150b4f037e0ce915cb
07be07a915bf37dae6e5905999673984afaf63e013208e793b3e17735f8e319d8f00d816b5c72b201398a98cf011da07
edc7cfe44c9049944998da4795b2cd3191c206084a832fe47e1fe938b3e0c4e82bc14917a112ab0a3a3b3a9b09946397
018f8b321bd07c818cf3f3924f6081bf0016c38265024e592040bf01967b1b3d00e78679009e2b913af5858b808a3488
1047655ccaabc88390ee96a81c910c31a54faf92cd24646af748aca13c4455b182eb108715a8a9b59436097547ec9722
762baa91fd87686311f174ec757501ace680d70c1d81e02314e71af99b05c0ebbae45b71465525944b507c0b0b9422a2
a1ba1b028b52fac4a7c325cad1e94a4079d3ed6a3bc178c1d93dd71abfe139026684ac6e89aa8bbee35e38c2a1f75a86
025f5a00e66411248e5b82a7212f6c24bdff350279358462517f691ab341804cac01be1a857aee49363f3bf99c740251
6c33925e5cddd56b8eca66cc92d1909d1ae435017b2c1805cf5d3a7bfac3923666469166d4a331dd6bd1baa7a6a1ad7d
7ac6c7b81830ed52a08042d87256fb547f755dfe61ce80f6d4a124e82a5b913fef0496d4
"""),
    "IQ1_S": ("07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a", """
78da755b8b56244b0823ffffd1ec3a9504c2e89eebc5d69e7e54410801bbdf3fd056e50f405b5dfc7d9e807322688b1f
285d911f046d15e242381704edffd3e3063837826ff8f9ef73b7e2f3d67a10d0fedcf6734cfb73f9e2c7df79cffefcf8
73cc07af7a167c81fa5cf15df07d8ec700cf6ff039b05f18b4ff4d2c00ce4280f6e76e7b61701608b43faf07ae37f858
e0f3bd63c442e22c28687f2ec3fb82d78905c75978d0d6d900d07e9e82df7efe07da7a1b82b33125fbce7c8fff7e8e7d
0b6d98bee0ef2b3612b49f8f2f4ffc9cf6f97ddb23df23576c78d142c7a8f064d056211c04b4b314cf41aad261405b76
1cf0bc67a163a463fd2c13b8aebf391a68ab8ee37d6efcfc17effaef18b49f07a11f2c47fdf8c172581cc7955371517c
128e4383f6b3eb203e80ab093efd72781cc707ed07175620e0040468dfda110f56a07cdc0c0c741007302e2be429d9d2
3122c03edb032e3fb8fce072bffb80d78f00c409447d7d966105264e8082b618a8f522e33d0e9f0f5cc71db85afacfe5
572003fa794560e3043814e881aee56094131e1472e85f80a81b1de1cd25efa5176af70650bcea1dabe0a7ebb86ad907
f4eca07d30f40064ff4640f560a71e5ebcbb09b06a5f01b402b6a2858e5191891e0c3010dfe7c1cff14998a10af1642f
5c5ef601d719cc74e0c540f4049f0b7c1e70bd41b4d9000bdae77ef3e6025ed03e3799dc4a8c706cf506d705cc021706
793328b84d5cdce2623c0c590f333b20802f5ae8183c26f0bf65dc09a0c1e74464f87ab6683f0f568ce60786d83baf44
52b27856b95a8fa8589687684df4057d0ffe9e1e047952211214901ed6b304555cb7ed793809ac68a1632634203d5509
ae68a16364e21364f76c4124442831daf32b1265d142c7e031329182f6e5c3892041077373c3c78c0d7e35f83dedf390
e77f9bc1414c6e5c89099abfa775e4329143091dfcb9ac12fc7bb187c72be1172d644900005a1281aa24003f060bb3f4
8ef5928e1145e0875aa0802110729a8e9b9338613e2ca201da02ad42ed13518c23302e1621418f8f17886a1bf10a3c6f
20bf56088bc8081945688a163a068f9184a7de863c3e063e2d9f9bcf075e2f08113df1f1aff7de1067c0f2a9cf05417f
5a294b4b55482205da2a122bf0f8dde9dd9e1f2674811900bcefb378b6a30a1b62260e216ce9a81ec0fc3cc44da480ac
7c405841d09b550ec1c3217a62638f2d0df1139b79797a88a0d88621ba27474c56541613a51be2489436ea75a0c6644a
4539a396d109460309ddc386e515985d3b84546f454431766b8d71082b689d8298b94122fbe824481f5fa6de4b0ada97
97c1fa6c082f0ef105ad529d8830b184f9987eb008724d480f89a879722603822dc1ca4185d99443ac5f3e05f328fd60
9fa29ca7bd0682882b45cbb5c46844cc4bf6018257f6a517309d804bb009fcb345fb1c0384e9614a22faa07d703c9481
cc9b1e474ce3fa62332d2d45b14030f3a2850a86473d18eaaee01f2c4c21815350a8561077e85d34ad4243e4dfd4a617
6901e37c15223805094e618253a080964b6746a9c28598eabd56ea906bc8c3dfb60e0355a103dab71d8ce3a5588005d0
abbfb87f603cafc208a740d22bf48ad95d28e9cbd48f8c182ca0de63318e57418553586989dec7a6d0c229b8406beda2
b7ea6479cc329622be52a6aa3f642926bd29d85cc576c83fd551ed4d898523f31c79e75439aa6654c57ccb3b156cddb2
8d2b8a4e5946728ce49792ec5229ab483e7145d2bfcb284646b18d6656cf6c6f99e3ca18e69294272c3f0869855a4736
903cf0a06715b42ccbcb626a65796c1120cbd75bb6fa8c538ebae212e29ff2b3443e440a9065a7b75ca02f70ee0d2aab
6c3ce5a24b23414365b957a7bc33371457516e504cd629cc4f99e554d3593e79654e79e402de6551473953a77c719902
17fa5196a8fcf02b9d72c2e5436599a032804476ca004b9db70c489aef5ae00ffa2eda6e255612591dbade49cf4bf4fc
d070d16e33834a5a3d95b94a02c8e3821e5ffa5ba4bd5332cb1544574553c915d0411f0d3d95f45034d01e7ee99f4bf3
a46f5fb4cdc94b607ce816080656b89356b9563b346ae8d3a14b4aa10a85438f2e2d121db210443a24fa53a23da23797
c61cfa52d4394d5fa49890ae14e9caab5a562dddbfd3809bee9dde998994be8d284c9f373d9e2ed3579ab4c8afdaacb2
8ba2ee8745cecab465a8e94c4775d28f8b56a50d9cf420126b412c5460a9b8930604ffbdb5e9ef346010ad501b4760ab
23b4c9698e0a68d8ae84e73a706c1fec845dbb6a27bc5e38ad039f56c83ae1b10e1c0aee4602eb80a73a7024181af821
cce0c08aabdd0eb8f80b0e9ce315cea2b27504c61386ae3e185e0a2bb3f0fe3d3cea84c3ca80e1de4e759d6e6af7ec60
3b6ec2b8b6eadfddcf19b6d29d8c3dc76dec039d6e5067bbeb6cafb715b9bd75b6d359e30aa92a252ab7a3cef2df65af
afe526da685991cb5b7596b172b9ea2c8f43a2f2b5ebbc8e9355e763fb712b1fabceedbd4be7f276ea3a4271e58ffd69
fdc31192f503203ba53aa12b4fc4119ef5419c0b749d0b81521f52a8ae2358eb463802f6bd71573e00ce8348e8a692c8
4a9d7483fbbc85f0423e7857be402fad720be5b5342031c7fdc2d4a92da8ffb500e25ebd723de81e5b78af853d1b7ab5
7038c2bc16126741bbcec252b897d25223c586904fc9887cef7b23c08d40233604b40dfe9c560d81da3deeb5616a14d4
691468e35ead3d1bd7bbd9b536b22b3714a7d150a7e10089f3951b8fce0defa160b1f17d371ed95191822547903452a7
8151bba8d88e52e9185de920388ed21bac1765ec4a07c2698ce80bc7b1bad2c1701daddd7a926385e375a503ea12d4ef
dfd1724ccf9a1c07857a1fc741f187a3aa3153b25de1c07a855eefbc9543210d85bc478bd7c808e8f8a2e00a009efa54
2e304e22207a4d2fc143263720dc38ea8ac0d092774c9d4cc0744c8b609a174f39b3784a7ddfe253af5993e9da9365fe
12785650eb8f40c4ef01891b98db19b468ab1206031437407b7761dc6d71e9aeee81ba051daa3a5cf3d672596c4cb881
dd5bcd5c811eead804ba7b8aa8e85c6ad84440d04b5bdac0d0ab96da40d1958081031c1096d117d0084069679e5d158f
a4a6d2b1a31a75b5e9adc82a11ae122dae461535b32e17c07080ac2b010c07c83a58d870cc0af2f00d705d0974388007
39e548d2bf02200e1042b611c048d47043531d04b72eca935df47e7a6578d968bf751aa192ccb58a5d09b4f956f053f5
01dea7f3808d7c90174c8b1fb012c4332b1aae5a826e440316b2d031811de51e8f345f0f6f2cc017f6bae98dc3504e43
574f2a11dd2276cf4cc44e0cbd7a38162f5603d8a37d7ef36c0cabf8e94daa31a94caed027c1382910bcd550c61f89a7
87696522ea359340b1104b439712a704d55d91a87a5d6a2b766670d00eb64a6ef073e0e7b077b8730cd98d6e9c86374e
e35bbd1731c433deebc6b8864d6ec2ec1cc375e35c2da33a0d749c46ba9a3a66a0bd44eb197ba528aaa9ac49cc1267d4
62ec1c5775e246c518aa1379e778e977424736f4154137c1778e77ba05ae96999874e778a67b86ea7d49ab91323b8401
3128803330a0965c9dc1019c01029c4102138e8e713f750f4c3ce4f2670ccf312409c884a443ad73934304c5a2754d4f
728d87c1aa4bc5b89735acce312d2397a01d87e808533bc8e04cf6748e3f69ecc9ad2a25db3a8311020b2d8e10d3e340
62351d633e2654c8b19e2158398ee34b3a6b280be899d9b2206a09753c21aca8ef1c637189dd3996e21eb6bc87bdc621
785d31d0f145f8dedd8d0938031f6a19abc2eb1cdff0196af6d66e2aae964cdff10a55883dbd377e6ec4c335198d1ecd
c4c5f422a26d4ed2d8258f2903c70d3ac70afc460a4211d9ceb1001fa8d76da29bed7d97589ded77af94be448c3bdbe7
5e49b5cb3dd2d7d1f6365537f55105ddd196fe22dc9ded63136f5c029e6d5e0f8dfc45cc3ba79b4dd4358853671047a9
57a1d6bbc9b208bd9a1822f69ded4f8b8915539d4305b555e2a89d6d4393f2caf69e27fb3aa7d76012a0a4d431b535d4
934ed9fb22ab70e86c77b98050648871dd02a2b38d040ab9fe5389ce369067cc556828e2dc9def688bb8d7d0d9d630c3
eb6c5b381556745da750e96c33f81d3adb068e780feb2007a6a4d874caf7ee1aa920ea94e1cd404dfd1b5928a51ceec2
a953c63683955cdd293f5b5cef9495cd783b555b534ca5924e99d70cd95cb7b72a37036195b2a8d7b4527d723173644d
4356a54c0920274f4dea3a54091c1910f8a330ecd55bdd93ace8a842fd30b780d4001b1fdc836cc27ac80aab52be7207
58ac9d7aabff7649acd2ac51acae377b9adea6d890d80c2a64196b00c3127acb2996d09ca558d974ca21fe9b9b4e99c3
856e272a7148600ae04e14f14c94e406457347d44da1dc2917b8f2925769b7eb94f93885b4396796e5f64d15c32ea72b
cae1450e111d7981b34053e0a620eaaf423c0bf05e31b12bc7ceb2cccc41e598caadce32cacc426593cba38e72c712a9
deb0b30c3133114750cc769611662e2a1b965030434f6b305215b18657209b347f46596afff583e9b829ad529304884e
ba6c71c774f80c60c2839824fd8f8e9a3275d2cb2568040d1ccf202474d23a5f4c5c4bd8d749cb7c8a6898ff985034a8
f734da1e000dfa6186a8e926d38e1cbe4727bdb0f072d2344e9ab6e0a2b42b5756175d69f20a309d69c94ac715649406
543bb73b005b449e0893a8291817a6b958ef80474b242e42088b9d7006939c0ef8c1811f823578e3f993823ec2907280
3186a518f7c45f9de16e468f33608b3368ab7054f5dc193646a04ef777852077572eee745b7fc94dc5e6353261f76afc
2a6c893d69fb95edb5ada814bcba379a8f188533088c33108c3318acc79640d6797baf2ecee0b03eaed33b7fecb3f4ef
1f33390c0f
"""),
    "IQ1_compact": ("1d82676b00b2685044664a7ec621060629bae148f0b360af528814ee91702e8b", """
78da0d97b1cab2500040ef45c5e58a8a468bd12b281a2d7e7445a3c5c8a868297c05a3c4a5e8d5148d1623a3a2a5f015
8c9296a4ff7f82b31c389cdfaffa15bfcfaffca5bff097ff1ebfdbeffa937fe847fce08ffb6d7f9b5ff0f37ff8e7fee6
bfe96ff27b7d8b6ffa8dbfd137f9eebed957ff2a5fedcb7cc197fa4a5fe1cb7feb5fef6b7fcdaff175bebfaaaa3e5559
85555e3daa5b75ade40a5564255462b5ad365550f9955de1caaadc6a5e4dab4995bee257f4ca5efa4b7b8117f5125edc
cb7e592fe73ff85514c5b3088b7db12b2e45a7908b56c116a8200a50c0822c9a45a3e08a7a512bd6855de0a257748b59
312a9c62588c8bf8993cf5a7fa649fcc133ce967f3293df9a7f8f49ef6d37c5acfdfa7fa7c3ee527fce49fc7e7f6b97e
e40ffac00ff7d97e369fe0e37ff0c7fdcc3fd3cfe453bcd377fc4edee777f6d6dfec1bbdc15b7a0b6ff16dbfcdb7f1b6
decefb5756e5a72ccbb0cccb47792bafa55ca2922ca5922bb7e5a6f4caa0f44b5cbae5bc9c9693f2784c8ff131399e8f
d9513faa47f6088ef4513a0a47ee281eeda379348eb3a373fca6aff499bed3637a48c3749fded3737a49e5b495b2294a
999448410a53326da65cba4cfb294e67e9284d0ff1213a6487ce41396807e6000ef4813a0807fee01dec8379300ecee1
1b3fe3771cc761bc8f93f81e9f623d9663256ec7ad18c5440c6218937123e6e27abc8c57f12036631cf7622beec6b378
143bf138aec2222cc3348cc3308cc224ccc3479885b7f01aeaa11acaa112a290098910843024432a944221e4423e14c3
6db80997a11706a11f0e423b34431c1aa1157643379c874ef88d5e51113da3308aa27db48beed129ea447f911ac9513b
6a452802118ce8888ca44888b8a81e89512d5a447ed48f70348ac651ba8ff6d95edfab7b65afedd93dd8d37b6adfdc4b
7b61cfefc5bdb7b7f7e6ded91f93431226bbe49e64c95fa22672d24e50422420810999504933e1925ab24aeca49fe0a4
97cc9261324edebb6877de9d76ea4ed9693b76c7ecc08ede493b7e27eebc9dbd3376dddd2faff24f5ee6619ee78f3ccb
6ff93597739493b99473f936dfe441eee73877f379eee4d37c9217f7f41edf937b76ffbbab77ed0eeef49dba4b77e1ce
ddf9bb771fdc8dbb7577eedfc7e7513ed247f8c81f8fc7ed717dc80ff4800ff2c13dd68fe0e13fec077eb88ff963fa98
3c8a737c8ecec9393bab67f9ac9cb533730667fa4c9df9b377b6cfe6d93acfcece7fbdc3ec9e5db24e2667ed0c654406
32326b645c56cf56d92033339cf5b26e36cb46d9301b67c5e9783a9c925376d24fda099c9a27e9249e96a7c56970ea9e
7eb7eaf6b995b7f096df1eb7dbed7a936fe846dcb8dbf6b6b90537ffe6dee6b7e96d727b5fd24b7c492ed945b96817e6
022ed245b8f017f1e25d0617e3625d4617e7f2bb56d7cfb5bce6d7c7f576bd5ee52bbac22b79e5aedbebe61a5cfd2bbe
bad7f9757a9d5c8b4eda893a5947eb301dd0a13b5447ea081dbe6376acceac33ecfcf4affed29ffa5b3fe8a11ee97b7d
a7dff5937ed165bdadb774a4133ad0a14eea94cee975bda6aff5a5bed0077a5fc7baabcff4b95efca57ff15ff497fde9
7fcc1ff8a3fe843ff16ff567fe397f5f355413f5a2ca6a5b6da9482554a04255521b2aa7d6d59aba5617ea4a1da87d15
abae3a53c7ea57aee4422ee5548ee5508ee444cee54cbecabaaccab2acc89accca482664204399964959920599937959
9437f252f6e440b66553c6b2215b725776e4a93c91bf4aa1bc95580995bdb253eeca59b9281de54f9195b6c22a486114
a04085541a0aa7d495b5e229be622a5899292365a814edb41db677edacfdd7d6da6c1bb4e9b6d416da7c5b6c7b6dbb6d
b68db6d576da5fadd09e5aa91db5580bb5bd76d7ceda49eb68b2d6d290c668840634a8915a536b689cc66b356da1adb4
be863543eb69336da40db5b116b5d496d2d25aa045b7a896d0125b66cb697dd9175bb04ff6cd1ed890ddb177f6cc5ed8
0e2bb36d16b1040b58c8922cc7d6d905bb6231db635d76c60ed9f1ff507cd01b952845310a5184f6284139cad009ddd0
15e94845325290865884108308041044342211852424200ef148441be4211b9908230359c8450e9aa02ff3640e4cc8ec
983b7366fe18996931882118c04086641a0cc778cc80e93398b1982e33625e4441a4444c844444ec8984b813197123ae
844ea8844c288446b408964004410002123441121421110d422038822744624b04844fd8844960c2202c62468c088798
105f50811728c013bcc111a4e00062108208246007eee00c32700217d0013af8032a908102da40032c40800104000002
1a9080024d2001017080077520821a588325f0c00af860006c60020c0cd0031698811170c0108cc10f7e61055ff0093f
f00d5318c310ee61027378870f7886193cc11bbc401dca50816da8c1166421820c24208010d290841494a0003928c20d
f4e0020670057d68430cbb700e1d38845338862fbaa09ff49b3ed221bda7eff49596e936dda2114dd08086344d937493
6ed002cdd11b7a450fe83e8de91e3da3c7f497acc8822cc9948cc9908cc884cc489d54499954488d6449443224410212
9234499214299102c9913c29926bd22357a44d9a24260db2475aa443bea80f15523b2aa732ea445d28996a531a852840
418aa648aa4171549daa516bcaa7fa14a60caa4775a9195534e366d44c9a59536db24dd0844dba4935a5a6d0e49b6273
dd349a4ef32bbda4a7f4960e5228dda58774922e922c69129280042552e2245eaa494bc997fa129666d2501a4b69236a
248d4e436f280dd0800dbad16c780dbb61349c462a1c845088849d70174ec245e8087f822cb485968004420002144881
129a4243e084a5e0092b6120f40553c08221f484ae301346c25828b80f57722917721197702a27730aa7712c87388203
1ce4484ee2048ee3784ee416dc8af3399bc39cc1595c979b730e37e4a65cc5bff990cff9137fe32f7c8797f936dfe211
4ff080873ccd537c93e7f83abfe537bcc7fbbcc91b7c8fb778971ff1437ec247f5a49ed5f53a530775aa2ed5c5ba57b7
ebbdfab0fe155fe2510cc5bb78164fe245ec88ba288b8ad8169148884084222936454eac891b7129fa221667e24874c4
b198d6a2dabea6d7d49a56636ba046d7a89a50e36a626d51336bbd5ab736acfdb6d5f6b32db7f9f6b1bd6daf5b79cb6e
d196d8c22db9e5b6dbed661b6cfd2ddebadbf976ba9d6c8b75ba8ed7d13a59676b7dadaeb535bb66d6600dd7f49a5c0b
6b7e2daebdf56a6dae8db5b576d6bf4db5f96cca4db8c9378fcd6d73dda00db12137dc66bbd96c828dbfc11b7733df4c
37934dbc4c96fa525da22558524b69292cc5a5b9b4965fefed1dbcd0db7927efe2753cdd93bdb6873cc2031ef4488ff2
388ff7ea5ecd5b7b4b6fe1adbc81d7f7b0d7f3865eba8816c9225be80b75a12d5a0b760116e4825a480b7e515b780b7b
d15d8c16bfa00a3e411984411e3c825b700df4400e50400464c00562b00d364110f8010edc601e4c834950ac9eab7415
afa255b6d257ea4a59692b76c5acc08a5a492b61e5ad8c95b572563fbff23f7ee9877eee3ffc9b7ff5651ff9840ffdad
bff103dff7b1effa737fea4ffc62900ea2c17e900cb2813e5006da000ce801351007b58137b007e6c018580367f0b55f
f6d37edb473bb4f7f6cebedb67fb645fec8e2ddbac8d6cc20636b449bb6173f6d25ed87d1bdb3d7b668feca13db68b7e
da8ffb493febab7da5aff5d93ed3077dbacff7c5bed737fb467fdcff9a2ff3691ecdd0dc9b27b363b64c64122630a149
9ba4d93425b36172e6d25c987dd334b1d93367e6d8fce1027f70898f38c5310e7184137cc719bee02bd6b18a65ac600d
b318610613186088694c620a4b58c01ce6b188d7d8c301b6711f9b1863035bb88b5d3cc70e9ee209fe1a2fe368844662
e4c6c9b818b2d1363403198c010c68900667d48d8db13456866ff40dd3c0c6c8181a63a3e845bda497f5f49ed2637b4c
0ff4608fea093daee7f5ec9ed1b37a4eef653dadb775b40e5668edad9d955b77eb6c9dac8ef567c956db6a59c8222c60
418bb41a1667f156cd5a5b4b6b60f52d6c75ad9935b48a6ed8cdba6a57e96a5db60bba7457ea7a5dbb6b7671d7e8fedc
cafdb8a51bbab9fb706feed5955de4122e744977eb6edcc0f55decbaeedc9dba13b798bd67e92c9e45b364b69b29336d
86666046cfa899341366de6c30ebcf8c9935abe69f79393fce93f9637e9b5fe7f21ccde19c9c73f3ed7c330fe6fe1ccf
ddf97c3e9d4fe6c9281be92375c48e881118d1236a248db8113faa8fc491377a3a6fe7e81c9cd0d93b27e7e2fc39b283
1cc2010e744887736aceda593a9eb370564edfc14eefff7ca6c368b81bde87d9501d2ac3d6901982211cd2c3e6b0315c
0c07433c3486d670361c0d87c3dfb49a7ea6e5349f3ea6b7e9758aa6c4144ec9e976ba9906537f8aa7ee743e9d4e27d3
621c8f93f17d9c8df5313b06636a2c8df9b1381e8c8df16f524d3e9372924f1e93dbe43a4113620227dbc966124cfc09
9eb893f9643a994cfe01dfb46898
"""),
}


GRID_FORMATS = ("IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_S", "IQ1_M")
PACKET_SIZE = dict(zip(GRID_FORMATS, (13, 12, 9, 9, 8, 6, 6), strict=True))
CODED_SIGNS = {"IQ3_XXS", "IQ2_XS", "IQ2_XXS"}
IQ1 = {"IQ1_S", "IQ1_M"}
MASK32 = 0xffffffff
HIGH = 0x80808080
LOW = 0x01010101
U32 = struct.Struct("<I")
S8X4 = struct.Struct("<4b")
FP32 = struct.Struct("<f")
FP16 = struct.Struct("<e")


def word(x):
    return U32.unpack(FP32.pack(x))[0]


def f32(x):
    return FP32.unpack(FP32.pack(x))[0]


def half(x):
    return FP16.unpack(FP16.pack(x))[0]


def dot(x, y):
    assert len(x) == len(y)
    return sum(map(operator.mul, x, y))


def dot4(x, y):
    return dot(S8X4.unpack(U32.pack(x)), S8X4.unpack(U32.pack(y)))


def pack(lanes):
    return int.from_bytes(bytes(x & 255 for x in lanes), "little")


def bfi(mask, selected, original):
    return ((mask & selected) | (~mask & original)) & MASK32


def guard(x, mask):
    return bfi(mask, (HIGH - x) ^ HIGH, x)


def positive(x, mask):
    return bfi(mask, 0x01010100 - x, x)


def naive(x, mask):
    return ((x ^ mask) + (mask & LOW)) & MASK32


def spread(n):
    return (n * 0x00204081) & LOW


MASKS = tuple(255 * spread(n) for n in range(16))


def restore(z):
    low = z & 127
    return low | ((low.bit_count() & 1) << 7)


def sign_checks():
    assert len(KSIGNS) == 128
    for z in range(256):
        restored = restore(z)
        assert restored == KSIGNS[z & 127] == restore(restored)
        assert (restored & 127, restored.bit_count() % 2) == (z & 127, 0)
        assert (restored ^ 128).bit_count() % 2 == 1
    # Logical sign-ROM requests at the repacker boundary. The packed decoder
    # already restores parity using its sign bytes and issues no such requests.
    reads = []
    def rom_byte(z):
        reads.append(z & 127)
        return KSIGNS[z & 127]
    for first in range(0, 256, 4):
        selectors = range(first, first+4)
        reads.clear()
        reference = tuple(map(rom_byte, selectors))
        assert len(reads) == 4
        reads.clear()
        assert tuple(map(restore, selectors)) == reference and not reads
    for n, mask in enumerate(MASKS):
        bits = [(n >> j) & 1 for j in range(4)]
        assert spread(n) == pack(bits)
        amd = pack((0x0000ff00 >> (8*b)) & 255 for b in U32.pack(spread(n)))
        t = (n * 0x10204080) & MASK32
        selectors = [(0xba98 >> (4*j)) & 15 for j in range(4)]
        nvidia = pack(255 * ((t >> (8*(s & 7)+7)) & 1) for s in selectors)
        assert mask == pack(255*b for b in bits) == amd == nvidia
        for z in range(256):
            raw = bytes((z, z ^ 0x80, z ^ 0x35, 255-z))
            x = int.from_bytes(raw, "little")
            low = x & 0x7f7f7f7f
            p = low ^ (low >> 4)
            p ^= p >> 2
            p ^= p >> 1
            merged = bfi(mask, low | ((p & LOW) << 7), x)
            assert U32.pack(merged) == bytes(restore(v) if bit else v for v, bit in zip(raw, bits))

    # Adjacent digits vary independently at all three carry boundaries.
    trials = 0
    for j, a, b in product(range(3), range(128), range(128)):
        lanes = [1, 127, 1, 127]
        lanes[j:j+2] = a, b
        x = pack(lanes)
        assert HIGH-x == pack(128-v for v in lanes)
        for sa, sb in product(range(2), repeat=2):
            mask = MASKS[(sa + 2*sb) << j]
            expected = x + (((-a & 255)-a)*sa << (8*j)) + (((-b & 255)-b)*sb << (8*j+8))
            assert guard(x, mask) == expected
            if a and b:
                assert positive(x, mask) == expected
            carry = (sa and a == 0) or (sb and b == 0 and j+1 < 3)
            assert (naive(x, mask) != expected) == bool(carry)
            trials += 1
    assert trials == 196608
    assert naive(0x100, 0xff) == 0x200 and guard(0x100, 0xff) == 0x100
    assert positive(0x100, 0xff00) != guard(0x100, 0xff00)

    # Exercise a real signed four-lane dot, with the variable lane surrounded
    # by mixed signs and by both extreme activation bytes.
    trials = 0
    for mag, neg in product(range(128), range(2)):
        x = pack((1, mag, 127, 2))
        mask = MASKS[0b1001 | (neg << 1)]
        signed = guard(x, mask)
        for act in range(-128, 128):
            y = pack((-128, act, 127, -1))
            direct = dot4(signed, y)
            plus, minus = dot4(x & ~mask, y), dot4(x & mask, y)
            assert direct == plus-minus == 128 + (1-2*neg)*mag*act + 127**2 + 2
            seed = 0x7fffffff
            assert ((seed + direct) & MASK32) == ((((seed + plus) & MASK32) - minus) & MASK32)
            assert abs(direct) <= 65024
            trials += 1
    assert trials == 65536 and 32*127*128 == 520192 < 2**31
    print("  128 parity bytes, 16 nibble masks, 196,608 adjacent pairs and 65,536 signed dot4 cases passed.")
    print("  Selected zero in byte 0 carries into byte 1 in the naive flip (0x00000100 to 0x00000200).")


def load_grids():
    grids = {}
    for name, (digest, compressed) in ROM_IMAGES.items():
        raw = zlib.decompress(bytes.fromhex(compressed))
        assert hashlib.sha256(raw).hexdigest() == digest, name
        grids[name] = raw
    grids["IQ1_M"] = grids["IQ1_S"]
    assert tuple(len(grids[f]) for f in GRID_FORMATS) == (2048, 1024, 8192, 4096, 2048, 16384, 16384)
    assert len(grids["IQ1_compact"]) == 4096
    return grids


def ternary(code):
    return (code ^ 2) - 2


def compact_word(entry, half_index):
    fields = entry >> (8 * half_index)
    return pack(ternary((fields >> (2*j)) & 3) for j in range(4))


def grid_rom_checks(grids):
    alphabets = (set(range(1, 16, 2)), {4,12,20,28,36,44,52,62}) + ({8,25,43},)*3
    counts = []
    for fmt, alphabet in zip(GRID_FORMATS[:5], alphabets, strict=True):
        raw = grids[fmt]
        assert set(raw) == alphabet and 0 < min(raw) <= max(raw) < 128
        width = 4 if fmt.startswith("IQ3") else 8
        total = 0
        for start in range(0, len(raw), width):
            # The signed byte oracle uses only the ROM bytes and scalar signs.
            # Cache its 16 possible results per half for the 256-way IQ2 loop.
            halves = [raw[p:p+4] for p in range(start, start+width, 4)]
            words = [int.from_bytes(h, "little") for h in halves]
            expected = [[pack(-b if n & (1 << j) else b for j, b in enumerate(h))
                         for n in range(16)] for h in halves]
            for signs in range(1 << width):
                for j, x in enumerate(words):
                    n = (signs >> (4*j)) & 15
                    m = MASKS[n]
                    assert guard(x, m) == positive(x, m) == naive(x, m) == expected[j][n]
                total += 1
        counts.append(total)
    assert counts == [8192, 4096, 262144, 131072, 65536] and sum(counts) == 471040

    wide = grids["IQ1_S"]
    assert grids["IQ1_M"] is wide
    assert Counter(wide) == {0: 6649, 1: 4860, 255: 4875}
    assert wide[8*1029:8*1030] == bytes(8)
    for i, (entry,) in enumerate(struct.iter_unpack("<H", grids["IQ1_compact"])):
        for j in range(8):
            code = (entry >> (2*j)) & 3
            assert code in (0, 1, 3) and ternary(code) & 255 == wide[8*i+j]
        words = tuple(compact_word(entry,h) for h in (0,1))
        assert struct.pack("<II", *words) == wide[8*i:8*i+8]
        for h, w in enumerate(words):
            codes = fields(entry >> (8*h), 2, 3, 4)
            assert byte_perm("sm_86", 0xff000100, 0, codes) == w
    print("  471,040 literal magnitude-grid/sign combinations and 16,384 signed IQ1 mirror lanes passed.")


def dyadic_subtotals():
    # Each output row holds all attainable second K8 sums, in increasing
    # signed-numerator order. Batch packing makes every individual FP32 word
    # observable, including -0, without 16 million Python struct calls.
    sums = range(-1024, 1017)
    row = struct.Struct("<2041f")
    eighths = b"".join(FP32.pack(F(n, 8)) for n in range(-2048, 2049))
    negative_zero = eighths[:8192] + U32.pack(0x80000000) + eighths[8196:]
    terms = {s: row.unpack(row.pack(*(s*0.125*a for a in sums))) for s in (-1, 1)}
    checked = 0
    for s, t in product((-1, 1), repeat=2):
        right = terms[t] if t > 0 else terms[t][::-1]
        first = min(t*sums[0], t*sums[-1])
        for a, left in zip(sums, terms[s], strict=True):
            assert F(left) == F(s*a, 8)
            table = negative_zero if a == 0 and s == t == -1 else eighths
            offset = 4*(2048 + s*a + first)
            assert row.pack(*map(left.__add__, right)) == table[offset:offset+row.size]
            checked += len(right)
    assert checked == 16662724
    for s, t in product((-1, 1), repeat=2):
        collapsible = any(all(s*a + t*b == u*(a+b) for a,b in ((0,1), (1,0), (1,-1)))
                          for u in (-1, 1))
        assert collapsible == (s == t)
    print("  16,662,724 IQ1_M signed K8-sum pairs preserve the binary32 subtotal, including negative zero.")


def scalar_grid(fmt, packet, grids):
    """One lane at a time, addressing fields by bit position in the K32 packet."""
    bits = int.from_bytes(packet, "little")
    lanes = []
    for i in range(32):
        g, j = divmod(i, 8)
        idx = packet[g]
        if fmt == "IQ3_S":
            w = i//4
            idx = packet[w] + 256*((bits >> (64+w)) & 1)
            value = grids[fmt][4*idx+i%4]
            sign = packet[9+g]
        elif fmt == "IQ3_XXS":
            value = grids[fmt][4*packet[i//4]+i%4]
            sign = KSIGNS[packet[8+g] % 128]
        elif fmt == "IQ2_S":
            idx += 256*((bits >> (32+2*g)) & 3)
            value = grids[fmt][8*idx+j]
            sign = packet[5+g]
        elif fmt == "IQ2_XS":
            idx += 256*((bits >> (32+g)) & 1)
            value = grids[fmt][8*idx+j]
            sign = KSIGNS[packet[5+g] % 128]
        elif fmt == "IQ2_XXS":
            value = grids[fmt][8*idx+j]
            sign = KSIGNS[packet[4+g] % 128]
        else:
            assert fmt in IQ1
            stride = 3 if fmt == "IQ1_S" else 4
            idx += 256*((bits >> (32+stride*g)) & 7)
            value = grids[fmt][8*idx+j]
            lanes.append(value if value < 128 else value-256)
            continue
        lanes.append(-value if sign & (1 << j) else value)
    return tuple(lanes)


def fields(control, stride, mask, groups):
    return tuple((control >> (stride*g)) & mask for g in range(groups))


def packed_grid(fmt, packet, grids):
    """Issue one lookup per index and return eight register words in K order."""
    assert len(packet) == PACKET_SIZE[fmt]
    wide = fmt.startswith("IQ3")
    groups = 8 if wide else 4
    if fmt in IQ1:
        control = int.from_bytes(packet[4:6], "little")
        high = fields(control, 3 if fmt == "IQ1_S" else 4, 7, 4)
        words = []
        for low, h in zip(packet[:4], high, strict=True):
            entry, = struct.unpack_from("<H", grids["IQ1_compact"], 2*(low + 256*h))
            words.extend((compact_word(entry, 0), compact_word(entry, 1)))
        return tuple(words)

    if fmt in ("IQ3_XXS", "IQ2_XXS"):
        high = (0,)*groups
    else:
        stride = 2 if fmt == "IQ2_S" else 1
        high = fields(packet[groups], stride, (1 << stride)-1, groups)
    raw_signs = packet[-4:]
    signs = tuple(map(restore, raw_signs)) if fmt in CODED_SIGNS else raw_signs
    words = []
    for g, h in enumerate(high):
        idx = packet[g] | (h << 8)
        entry = (U32.unpack_from(grids[fmt], 4*idx) if wide else
                 struct.unpack_from("<II", grids[fmt], 8*idx))
        for x in entry:
            w = len(words)
            n = (signs[w//2] >> (4*(w%2))) & 15
            words.append(positive(x, MASKS[n]))
    return tuple(words)


def index_checks():
    # Bit-by-bit assembly also checks index/delta interleaving across byte 4/5.
    for width, stride, size, groups in ((8,1,1,8), (8,2,2,4), (8,1,1,4),
                                        (16,3,3,4), (16,4,3,4)):
        for control in range(1 << width):
            bits = [(control >> j) & 1 for j in range(width)]
            result = fields(control, stride, (1 << size)-1, groups)
            for g, value in enumerate(result):
                digits = bits[stride*g:stride*g+size]
                assert value == sum(bit << j for j, bit in enumerate(digits))


def prepared_scales(fmt, packet, base, code):
    """Resolve the coded metadata into the per-block coefficient operands."""
    base = half(base)
    if fmt == "IQ3_S":
        return f32(base*(1+2*(code & 15))), None
    if fmt == "IQ2_S":
        return tuple(f32(f32(base*(0.5+n))*0.25) for n in fields(code, 4, 15, 2))
    if fmt == "IQ1_M":
        return tuple(half(f32(base*(1+2*n))) for n in fields(code, 3, 7, 2))
    if fmt == "IQ1_S":
        code = packet[5] >> 4
        scale = f32(base*(1+2*(code & 7)))
        return half(scale), half(f32(scale*(-0.125 if code & 8 else 0.125)))
    assert fmt in CODED_SIGNS
    code = sum((v >> 7) << i for i, v in enumerate(packet[-4:]))
    unit = 0.5 if fmt == "IQ3_XXS" else 0.25
    scale = half(f32(f32(base*(0.5+code))*unit))
    if fmt == "IQ2_XS":
        return scale, half(f32(f32(base*(0.5+(packet[4] >> 4)))*unit))
    return scale, None


def grid_parts(fmt, scales, packet, act_scale, dots, sums, folded):
    """Return (term, optional correction) before either ordered commit."""
    b, c = scales
    lo, hi = dots
    if fmt in ("IQ2_S", "IQ2_XS", "IQ1_M"):
        term = f32(act_scale*f32(f32(b*lo) + f32(c*hi)))
    else:
        term = f32(f32(act_scale*b)*(lo+hi))
    if fmt == "IQ1_S":
        return term, f32(f32(act_scale*c)*sum(sums))
    if fmt != "IQ1_M":
        return term, None

    flags = int.from_bytes(packet[4:6], "little")
    signs = tuple(1-2*((flags >> (3+4*g)) & 1) for g in range(4))
    subtotal = []
    for g in (0, 2):
        s, t = signs[g:g+2]
        a, d = sums[g:g+2]
        if folded:
            n = s*a + t*d
            sub = -0.0 if a == d == 0 and s == t == -1 else f32(n*0.125)
        else:
            sub = f32(f32((s*0.125)*a) + f32((t*0.125)*d))
        subtotal.append(sub)
    corr = f32(act_scale*f32(f32(subtotal[0]*b) + f32(subtotal[1]*c)))
    return term, corr


def commit(parts, acc, successive):
    term, corr = parts
    if corr is None:
        return word(f32(acc+term))
    if successive:
        return word(f32(f32(acc+term)+corr))
    return word(f32(acc+f32(term+corr)))


def packet_checks(grids):
    index_checks()
    rng = random.Random(0x3637)
    tested = 0
    for fmt in GRID_FORMATS:
        for case in range(1024):
            length = PACKET_SIZE[fmt]
            packet = (bytes([255*case])*length if case < 2 else rng.randbytes(length))
            activations = rng.randbytes(32)
            a = struct.unpack("<32b", activations)
            w = scalar_grid(fmt, packet, grids)
            words = packed_grid(fmt, packet, grids)
            assert struct.pack("<8I", *words) == struct.pack("<32b", *w)
            dots = (dot(w[:16], a[:16]), dot(w[16:], a[16:]))
            accum = [dot4(x, y[0]) for x, y in zip(words, struct.iter_unpack("<I", activations), strict=True)]
            machine = (sum(accum[:4]), sum(accum[4:]))
            assert dots == machine
            sums = [sum(a[k:k+8]) for k in range(0, 32, 8)]
            scales = prepared_scales(fmt, packet, rng.choice((2**-24, 0.3125, -1.75, 8)), rng.getrandbits(8))
            act_scale = half(rng.choice((0.75, 1.0, 0.333, 2**-14)))
            ref = grid_parts(fmt, scales, packet, act_scale, dots, sums, False)
            result = grid_parts(fmt, scales, packet, act_scale, machine, sums, True)
            assert tuple(None if x is None else word(x) for x in ref) == tuple(
                None if x is None else word(x) for x in result)
            for successive in (False, True):
                assert commit(ref, 16777216.0, successive) == commit(result, 16777216.0, successive)
            if fmt in IQ1:
                toggle = 0xf000 if fmt == "IQ1_S" else 0x8888
                sideband = int.from_bytes(packet[4:], "little")
                changed = packet[:4] + (sideband ^ toggle).to_bytes(2, "little")
                assert packed_grid(fmt, changed, grids) == words
                deltas = ([1-2*((sideband >> 15) & 1)]*4 if fmt == "IQ1_S" else
                          [1-2*((sideband >> (4*g+3)) & 1) for g in range(4)])
                for h in range(2):
                    first = 16*h
                    lhs = sum((8*w[i]+deltas[i//8])*a[i] for i in range(first, first+16))
                    assert lhs == 8*dots[h] + dot(deltas[2*h:2*h+2], sums[2*h:2*h+2])
            tested += 1
    assert tested == 7168
    print("  7,168 full K32 packets matched scalar lanes, both K16 dots and ordered contribution words.")


def information_witnesses(grids):
    mobile = bytes.fromhex("ffffffff7777")
    zero_grid = bytes.fromhex("050505052409")
    for dense, expected in ((False, (-16, F(-9,4))), (True, (-256, -36))):
        low = (1,)*16 if dense else (1,) + (0,)*15
        a = low + tuple(-v for v in low)
        for fmt in ("IQ2_S", "IQ2_XS", "IQ1_M"):
            packet = mobile if fmt == "IQ1_M" else bytes(9)
            if fmt == "IQ2_XS":
                packet = bytes.fromhex("000000001000000000")  # High scale nibble in qh.
            base, code = (1, 8) if fmt == "IQ1_M" else (8, 16)
            scales = prepared_scales(fmt, packet, base, code)
            assert scales == (1, 3)
            w = scalar_grid(fmt, packet, grids)
            assert w == ((1,)*32 if fmt == "IQ1_M" else (8,)*32)
            dots = dot(w[:16], a[:16]), dot(w[16:], a[16:])
            sums = tuple(sum(a[i:i+8]) for i in range(0,32,8))
            assert sum(dots) == sum(sums) == 0
            parts = grid_parts(fmt, scales, packet, 1, dots, sums, True)
            assert commit(parts, 0, False) == word(expected[fmt == "IQ1_M"])
    assert scalar_grid("IQ1_S", zero_grid, grids) == (0,)*32
    for a0 in (0, 1):
        parts = grid_parts("IQ1_S", (1, 0.125), zero_grid, 1, (0,0), (a0,0,0,0), False)
        assert commit(parts, 0, False) == word(F(a0,8))
    small, offset = prepared_scales("IQ1_S", zero_grid, 2**-24, 0)
    assert FP16.pack(small) == bytes.fromhex("0100") and word(offset) == 0
    assert word(small*0.125) == 0x32000000
    mixed = mobile[:4] + bytes.fromhex("f777")
    parts = grid_parts("IQ1_M", (1,3), mixed, 1, (0,0), (1,-1,0,0), True)
    assert word(parts[1]) == 0x3e800000
    print("  Zero combined dots retain IQ2_S/XS and IQ1_M outputs -16 and -9/4 (dense halves -256 and -36).")
    print("  IQ1_S needs its narrowed offset. Opposite IQ1_M deltas give 1/4 from a zero half sum.")


def grid_cost_checks():
    reads = (8,8,4,4,4,4,4)
    assert tuple(r*(4 if f.startswith("IQ3") else 8) for r,f in zip(reads, GRID_FORMATS)) == (32,)*7
    assert reads[-1]*2 == 8
    sm_other = (95,80,67,75,65,37,37)
    amd, sm = [], []
    for sign_program in (("sub","xor","bfi"), ("sub","bfi"), ("xad",)):
        ops = len(sign_program)  # XAD also consumes the byte-low predicates.
        row, sass = [], []
        for i, fmt in enumerate(GRID_FORMATS):
            high_bits = fmt not in ("IQ3_XXS", "IQ2_XXS")
            address = reads[i]*(2+2*high_bits)
            parity = 9 if fmt in CODED_SIGNS else 0
            signs = 0 if fmt in IQ1 else 8*(1+3+ops)
            row.append(address+parity+signs)
            sass.append(sm_other[i] + (0 if fmt in IQ1 else 8*ops))
        amd.append(row)
        if ops >= 2:
            sm.append(sass)
    assert amd == [[88,81,72,81,73,16,16], [80,73,64,73,65,16,16], [72,65,56,65,57,16,16]]
    assert sm == [[119,104,91,99,89,37,37], [111,96,83,91,81,37,37]]
    for guard_row, pos_row in (amd[:2], sm):
        assert tuple(a-b for a,b in zip(guard_row, pos_row)) == (8,8,8,8,8,0,0)

    for indices, peak in ((range(64),4), (range(0,1024,16),64), ([7]*64,1)):
        for base in range(32):
            addresses = {base+2*i+h for i in indices for h in (0,1)}
            banks = Counter(addr % 32 for addr in addresses)
            residues = Counter(i % 16 for i in set(indices))
            assert all(banks[(base+2*r+h)%32] == residues[r] for r,h in product(range(16), range(2)))
            assert max(banks.values()) == peak
    for r in range(65):
        direct, staged = 5*r, 32+r
        assert (staged < direct) == (r > 8) and (staged == direct) == (r == 8)
        assert r < 32+2*r
    assert [64//s for s in (24,24+16,24+4)] == [2,1,2]
    assert [100//(s+1) for s in (36,36+16,36+4,32+16)] == [2,1,2,2]
    assert 36+16 > 48 == 32+16 and 36+4 < 48
    for rows in range(1,513):
        signed, split = 3+rows, 2+2*rows+rows
        assert signed < split and (rows != 1 or (signed,split) == (4,5))
        if rows == 2:
            assert max(100,signed) == max(100,split) == 100
    print("  Five positive grids save 8 sign instructions per K32 on each target. Splitting doubles dot issues.")
    print("  Broadcast/consecutive/strided bank peaks 1/4/64. Preload 32 and read costs 5 and 1 tie at 8 reads.")
    print("  Wide IQ1 cuts MI50 LDS residency from 2 blocks to 1 and pushes 36 KiB past SM86's 48 KiB limit.")


# Track 37. The source key includes the superblock bit. Keep physical decoder
# identity independent of the policy key used for a captured CUDA launch.
ARCHES = ("gfx906", "gfx1100", "sm_86")
REGIMES = ("GEMV", "GEMM")
N, K = 12288, 5120
RATES = ((47030, F("806.7")), (123000, F(960)), (327600, F("873.8")))
PAYLOAD = {0:16, 4:16, 5:16, 6:20, 7:20, 8:24, 9:12, 10:8, 11:13, 12:12,
           13:9, 14:9, 15:8, 16:6, 17:6, 19:32, 24:16, 25:16, 26:8}
BASE_IDS = ((19,), (0,5,10,26), (6,7,8,9), (4,24,25), (11,12,13,14,15,16,17))
FAMILY = ("uniformPacked", "uniformPacked", "split", "lut", "grid")

# kAllSourceFormats order. Columns from the audited manifest:
# source, raw, super, physical, strategy, plane/coded bytes, six kernel leaves,
# three bulk-coded ridges. The C tuple suffix is MT/minBlocks/MPerThread.
MANIFEST = """
IQ4_NL    4 0  4 3 18 18     D C32.2.4 D W128 F9 4a     17 37 106
Q8_0     19 0 19 0 34 34     Q D64     Q W128 F4 5r     31 69 200
Q8_1     20 0 19 0 34 34     Q D64     Q W128 F4 5r     31 69 200
Q4_0      0 0  0 1 18 18     D C32.2.4 D W128 F8 3a     17 37 106
Q4_1      5 0  5 1 20 20     D C32.2.4 D W128 F9 3a     19 41 118
Q5_0      6 0  6 2 22 22     D C32.2.4 D W128 F8 5r     21 45 129
Q5_1      7 0  7 2 24 24     D C32.2.2 D W128 F9 5a     22 49 141
Q6_K      8 1  8 2 28 26.25  H C32.1.4 H W128 F8 5r     24 53 154
Q2_K     10 1 10 1 16 10.5   D C16.2.4 D W128 F9 0r     10 22  62
Q5_K      7 1  7 2 24 22     D C32.2.2 D W128 F9 5a     21 45 129
Q3_K      9 1  9 2 16 13.75  D C32.2.4 D W64  F9 2r     13 28  81
Q4_K      5 1  5 1 20 18     D C32.2.4 D W128 F9 3a     17 37 106
Q8_K     21 1 19 0 34 34     Q D64     Q W128 F4 5r     31 69 200
IQ4_XS    4 1 24 3 20 17     D C32.2.4 D W64  F9 4a     16 35 100
IQ2_XXS  15 1 15 4 10 8.25   L C32.2.4 L W128 F9 5r      8 17  49
IQ2_XS   14 1 14 4 13 9.25   L C32.2.4 L W64  F9 2r      9 19  55
IQ3_XXS  12 1 12 4 14 12.25  L C32.2.4 L W128 F8 5r     12 25  72
IQ2_S    13 1 13 4 13 10.25  L C32.2.4 L W64  F9 5r     10 21  61
IQ3_S    11 1 11 4 17 13.75  L C32.2.4 L W64  F7 5r     13 28  81
IQ1_S    16 1 16 4 10 6.25   L C32.2.4 L W128 F9 3r      6 13  37
IQ1_M    17 1 17 4 10 7      L C32.2.4 L W128 F9 2r      7 15  42
MXFP4    25 0 25 3 17 17     D C32.2.4 D C32.2.4 F9 4a   16 35 100
Q2_0     26 0 26 1 10 10     D C32.2.4 D C32.2.4 F8 reject 10 21 59
"""


@dataclass(frozen=True)
class Source:
    name: str
    raw: int
    superblock: bool
    plane_bytes: int
    coded_bytes: F

    @property
    def physical(self):
        if self.raw in (20, 21):
            return 19
        if self.raw == 4 and self.superblock:
            return 24
        return self.raw

    @property
    def strategy(self):
        return next(i for i, ids in enumerate(BASE_IDS) if self.physical in ids)


def policy(physical):
    return {24:4, 25:4, 26:0}.get(physical, physical)


TILES = {0:(64,64,2,2), 2:(64,128,4,2), 3:(64,128,2,4), 4:(128,128,4,2), 5:(128,128,4,4)}
ASYNC, REGISTER = "AsyncAllOperands", "RegisterDecode"


@dataclass(frozen=True)
class Leaf:
    arch: str
    physical: int
    kernel: str
    params: tuple


@dataclass(frozen=True)
class Rejection:
    physical: int
    payload_bytes: int
    tile: int
    staging: str


def cuda_dense(p, tile, staging):
    if staging == ASYNC and PAYLOAD[p] not in (16, 20):
        return Rejection(p, PAYLOAD[p], tile, staging)
    return Leaf("sm_86", p, "MMA_s8", (64, tile, TILES[tile], staging))


def pinned_dispatch(src, arch, regime):
    """Immediate ROCm and captured CUDA branches at the single audited geometry."""
    p = src.physical
    if arch == "sm_86":
        key = policy(p)
        if regime == "GEMV":
            parts = {19:4, 11:7, 0:8, 6:8, 8:8, 12:8}.get(key, 9)
            return Leaf(arch, p, "FusedKpar", (32,1,parts))
        overlay = {0:(3,ASYNC), 5:(3,ASYNC), 4:(4,ASYNC), 7:(5,ASYNC),
                   10:(0,REGISTER), 9:(2,REGISTER), 14:(2,REGISTER),
                   17:(2,REGISTER), 16:(3,REGISTER)}
        return cuda_dense(p, *overlay.get(key, (5,REGISTER)))
    if regime == "GEMV":
        if p in (8,19):
            return Leaf(arch, p, "Q6Fused" if p == 8 else "Q8Fused", (64 if p == 8 else 32,16))
        if 11 <= p <= 17 and (N+255)//256 >= 60//2:
            return Leaf(arch, p, "IqLds", (256,1))
        return Leaf(arch, p, "Dot", (128,1))
    if arch == "gfx1100" and p not in (25,26):
        nt = 64 if p in (9,11,13,14,24) else 128
        return Leaf(arch, p, "WMMA_iu8", (64,64,nt))
    if p == 19:
        return Leaf(arch, p, "Direct64", (64,64))
    return Leaf(arch, p, "Cooperative", (128, 16 if p == 10 else 32,
                                         1 if p == 8 else 2, 2 if p == 7 else 4))


def manifest_leaf(arch, p, label):
    fixed = {"D":("Dot", (128,1)), "Q":("Q8Fused", (32,16)), "H":("Q6Fused", (64,16)),
             "L":("IqLds", (256,1)), "D64":("Direct64", (64,64))}
    if label in fixed:
        return Leaf(arch, p, *fixed[label])
    if label == "reject":
        return Rejection(26, 8, 3, ASYNC)
    if label[0] == "C":
        return Leaf(arch, p, "Cooperative", (128, *map(int, label[1:].split("."))))
    if label[0] == "W":
        return Leaf(arch, p, "WMMA_iu8", (64,64,int(label[1:])))
    if label[0] == "F":
        return Leaf(arch, p, "FusedKpar", (32,1,int(label[1:])))
    tile = int(label[0])
    return Leaf(arch, p, "MMA_s8", (64, tile, TILES[tile], {"a":ASYNC, "r":REGISTER}[label[1]]))


def dispatch_checks():
    sources, matrix, models = {}, {}, Counter()
    keys, fibres = {}, defaultdict(set)
    axes = tuple(product(ARCHES, REGIMES))
    print("  Pinned M1/M512 at N12288 K5120. Each GPU column gives GEMV then GEMM.")
    print("  Format    Phys   MI50             7900 XTX         RTX 3090      Ridge M (MI/XTX/RTX)")
    for line in MANIFEST.strip().splitlines():
        name, raw, superbit, physical, strategy, plane, coded, *audit = line.split()
        labels, ridges = audit[:6], tuple(map(int, audit[6:]))
        assert superbit in ("0","1") and len(ridges) == 3
        src = Source(name, int(raw), superbit == "1", int(plane), F(coded))
        key = src.raw, src.superblock
        assert name not in sources and key not in keys
        keys[key], sources[name] = name, src
        assert (src.physical, src.strategy) == (int(physical), int(strategy))
        assert PAYLOAD[src.physical] <= src.coded_bytes <= src.plane_bytes
        fibres[src.physical].add(name)
        for (arch, regime), label in zip(axes, labels, strict=True):
            cell = name, regime, arch
            result = pinned_dispatch(src, arch, regime)
            assert result == manifest_leaf(arch, int(physical), label), cell
            matrix[cell] = result
        for (rate, bw), arch, expected in zip(RATES, ARCHES, ridges, strict=True):
            mem = src.coded_bytes/bw
            first = max(1, math.ceil(rate*mem/64))
            assert first == expected and F(64*(first-1),rate) < mem <= F(64*first,rate)
            for m in (1,512):
                compute = F(64*m,rate)
                assert (compute >= mem) == (m >= first) == (m == 512)
                models["compute" if compute >= mem else "memory"] += 1
        mi, xtx, cuda = (" ".join(labels[i:i+2]) for i in (0,2,4))
        print(f"  {name:<9} {src.physical:>3}    {mi:<16} {xtx:<16} {cuda:<13} {'/'.join(map(str,ridges))}")
    assert len(sources) == len(keys) == 23
    assert all((sources[v].raw,sources[v].superblock) == k for k,v in keys.items())
    assert set(fibres) == set(PAYLOAD) and len(fibres) == 19
    assert {p:v for p,v in fibres.items() if len(v)>1} == {
        19:{"Q8_0","Q8_1","Q8_K"}, 5:{"Q4_1","Q4_K"}, 7:{"Q5_1","Q5_K"}}
    counts = Counter(s.strategy for s in sources.values())
    assert tuple(counts[i] for i in range(5)) == (3,5,5,3,7)
    assert Counter(FAMILY[s.strategy] for s in sources.values()) == {
        "uniformPacked":8, "split":5, "lut":3, "grid":7}
    assert set(matrix) == set(product(sources, REGIMES, ARCHES)) and len(matrix) == 138
    rejected = {k:v for k,v in matrix.items() if isinstance(v, Rejection)}
    assert rejected == {("Q2_0","GEMM","sm_86"):Rejection(26,8,3,ASYNC)}
    assert policy(26) == 0 and (PAYLOAD[26], PAYLOAD[0]) == (8,16)
    assert cuda_dense(26, 3, REGISTER) == manifest_leaf("sm_86",26,"3r")
    assert models == {"memory":69, "compute":69}
    q2 = sources["Q2_K"]
    assert tuple(math.ceil(F(p*q2.plane_bytes,64)/b) for p,b in RATES) == (15,33,94)
    assert all(PACKET_SIZE[f] == PAYLOAD[sources[f].physical] for f in GRID_FORMATS)
    print("  D/L/Q/H identify ordinary/grid-LDS/Q8/Q6 dot4. C gives cooperative MT.minBlocks.MPerThread.")
    print("  D64 is direct. W gives wave64 WMMA NT, F gives dp4a K partitions, and CUDA a/r is async/register.")
    print("  23 source keys, 19 physical codebooks, families 8/5/3/7, base strategies 3/5/5/3/7.")
    print("  137 leaves, 1 rejection. Q2_0's 8-byte payload inherits Q4_0 policy 0 tile 3 async, requiring 16/20 bytes.")
    return sources, matrix


IQ4_LUT = (-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113)
MX_LUT = (0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12)
IQ4_REG = (0xbfad9881,0xf6eaddcf,0x26190d01,0x71594535)
MX_REG = (0x03020100,0x0c080604,0xfdfeff00,0xf4f8fafc)


def scatter5(h):
    return ((h & 15)*0x02040810) & 0x10101010


def scatter6(h):
    halves = (h | (h << 12)) & 0x000f000f
    return (halves | (halves << 6)) & 0x03030303


def byte_perm(isa, first, second, selectors):
    if isa == "sm_86":
        bank = U32.pack(first) + U32.pack(second)
        selector = sum(v << (4*j) for j,v in enumerate(selectors))
        indices = fields(selector, 4, 7, 4)
    else:
        bank = U32.pack(second) + U32.pack(first)
        indices = tuple(U32.pack(pack(selectors)))
    return pack(bank[i] for i in indices)


def lut_word(p, isa, codes):
    regs = MX_REG if p == 25 else IQ4_REG

    def perm(lo, hi, selectors):
        if isa == "sm_86":
            return byte_perm(isa, lo, hi, selectors)
        return byte_perm(isa, hi, lo, selectors)

    digits = [k % 8 for k in codes]
    return perm(perm(*regs[:2], digits), perm(*regs[2:], digits),
                [j+4*(k//8) for j,k in enumerate(codes)])


def scalar_lanes(src, raw, grids):
    if src.strategy == 4:
        return scalar_grid(src.name, raw, grids)
    p = src.physical
    if p == 19:
        return struct.unpack("<32b", raw)
    lanes = []
    for i in range(32):
        if p == 26:
            v = ((raw[i//4] >> (2*(i%4))) & 3)-1
        elif p in (9,10):
            v = (raw[4*(i//16)+i%4] >> (2*((i//4)%4))) & 3
            if p == 9:
                v -= 4*(1-((raw[8+i//8] >> (i%8)) & 1))
        else:
            v = (raw[i%16] >> (4*(i//16))) & 15
            if p == 0:
                v -= 8
            elif p in (4,24,25):
                v = (MX_LUT if p == 25 else IQ4_LUT)[v]
            elif p in (6,7):
                v += 16*((raw[16+i//8] >> (i%8)) & 1) - (16 if p == 6 else 0)
            elif p == 8:
                v += 16*((raw[16+i//4] >> (2*(i%4))) & 3)-32
            else:
                assert p == 5
        lanes.append(v)
    return tuple(lanes)


def centered(x, center):
    return ((x | HIGH) - center*LOW) ^ HIGH


def source_words(src, raw, grids, arch):
    p = src.physical
    if src.strategy == 4:
        return packed_grid(src.name, raw, grids)
    if p == 19:
        return struct.unpack("<8I", raw)
    words = []
    for g in range(8):
        if p == 26:
            x = pack(fields(raw[g], 2, 3, 4))
            value = centered(x, 1)
        elif p in (9,10):
            x = (U32.unpack_from(raw, 4*(g//4))[0] >> (2*(g%4))) & 0x03030303
            if p == 9:
                x |= scatter5(raw[8+g//2] >> (4*(g%2))) >> 2
            value = centered(x, 4 if p == 9 else 0)
        else:
            x = (U32.unpack_from(raw, 4*(g%4))[0] >> (4*(g//4))) & 0x0f0f0f0f
            if p in (4,24,25):
                value = lut_word(p, arch, U32.pack(x))
            else:
                if p in (6,7):
                    x |= scatter5(raw[16+g//2] >> (4*(g%2)))
                if p == 8:
                    x |= scatter6(raw[16+g]) << 4
                value = centered(x, {0:8, 6:16, 8:32}.get(p,0))
        words.append(value)
    return tuple(words)


def synthesis_checks(sources, grids):
    for h in range(16):
        assert U32.pack(scatter5(h)) == bytes(16*((h >> j) & 1) for j in range(4))
    for h in range(256):
        assert U32.pack(scatter6(h)) == bytes((h//4**j) % 4 for j in range(4))
    for c, v in product(range(129), range(128)):
        digits = (v,127-v,v,0)
        assert S8X4.unpack(U32.pack(centered(pack(digits),c))) == tuple(d-c for d in digits)
        a = (127,-128,1,-3)
        assert dot(digits,a)-c*sum(a) == dot([v-c for v in digits],a)
    for p, isa, code in product((4,24,25), ARCHES, range(16)):
        codes = tuple((code+5*j)%16 for j in range(4))
        expected = tuple((MX_LUT if p == 25 else IQ4_LUT)[c] for c in codes)
        assert S8X4.unpack(U32.pack(lut_word(p,isa,codes))) == expected
    # IQ4_XS retains the signed source factor. The MXFP4 LUT stores doubled
    # E2M1 values, so the native staged multiplier is half the E8M0 scale.
    for factor in range(64):
        assert f32(half(0.3125)*(factor-32)) == F(5*(factor-32),16)
    for exponent in range(2,253):
        staged = (exponent-1) << 7
        multiplier, = FP32.unpack(U32.pack(staged << 16))
        assert multiplier == F(2)**(exponent-128)
        assert all(multiplier*v == F(v,2)*F(2)**(exponent-127) for v in MX_LUT)

    # Strip-local scatter uses a shorter pitch than the original source.
    # Store all resolved metadata bytes, including IQ1_M's payload qh.
    rng = random.Random(37)
    for src in sources.values():
        size = PAYLOAD[src.physical]
        pitch, start, width, blocks = 7, 2, 3, 4
        raw = [rng.randbytes(size) for _ in range(pitch*blocks)]
        planes = [rng.randbytes(src.plane_bytes-size) for _ in raw]
        slab = []
        for k in range(blocks):
            for c in range(start,start+width):
                i = k*pitch+c
                packet = raw[i]
                meta = planes[i] + (packet[4:6] if src.physical == 17 else b"")
                words = source_words(src, packet, grids, "gfx906")
                slab.append((struct.pack("<8I", *words), meta))
        for address, (data, meta) in enumerate(slab):
            k, local = divmod(address,width)
            i = k*pitch+start+local
            expected = scalar_lanes(src, raw[i], grids)
            assert struct.unpack("<32b", data) == expected
            assert meta == planes[i] + (raw[i][-2:] if src.physical == 17 else b"")
            for arch in ARCHES:
                assert struct.pack("<8I", *source_words(src,raw[i],grids,arch)) == data
    print("  All 23 source interpreters agree with packed strip loads, including each strip's metadata.")


def engine_checks():
    # The two IU8 operands of the gfx1100 instruction use signed interpretation.
    rng = random.Random(0x16832)
    a, b = ([tuple(rng.randint(-128,127) for _ in range(32)) for _ in range(16)] for _ in range(2))
    for wave, cols in ((64,16), (32,8)):
        owners = set()
        stage = 1
        # Stage both half-fragments using the wave64 row and bank swizzles.
        tiled = [{(r ^ stage, h ^ ((r//4)%2)): v[16*h:16*h+16]
                  for r,v in enumerate(rows) for h in range(2)} for rows in (a,b)]
        for lane, e in product(range(wave),range(4)):
            if wave == 64:
                r, c = 4*e+lane//16, lane%16
            else:
                r, c = 8*(e//2)+lane//4, 2*(lane%4)+e%2
            owners.add((r,c))
            partials = []
            for h in range(2):
                first = 16*h
                ref = dot(a[r][first:first+16], b[c][first:first+16])
                signed_dot = sum(dot4(pack(a[r][j:j+4]),pack(b[c][j:j+4]))
                                 for j in range(first,first+16,4))
                if wave == 64:
                    lhs, rhs = (tile[k ^ stage, h ^ ((k//4)%2)] for tile,k in zip(tiled,(r,c)))
                    fragment = dot(lhs,rhs)
                else:
                    fragment = dot(a[r], [x if j//16 == h else 0 for j,x in enumerate(b[c])])
                assert signed_dot == fragment == ref and abs(ref) <= 16*128**2
                partials.append(fragment)
            assert sum(partials) == dot(a[r],b[c])
        assert owners == set(product(range(16), range(cols))) and len(owners) == wave*4
    print("  Signed dot4, two WMMA K16 halves and masked MMA K32 preserve the two integer subtotals.")


def fold32(terms):
    value = 0.0
    for x in terms:
        value = f32(value+x)
    return value


def partition_fold(terms, parts):
    span = (len(terms)+parts-1)//parts
    return fold32(fold32(terms[k*span:(k+1)*span]) for k in range(parts))


def numerical_witnesses(sources, matrix, grids):
    terms = []
    a = (1,127) + (0,)*30
    for k in range(K//32):
        w0 = {0:1, 10:1, 11:-1}.get(k,0)
        raw = bytes((w0 & 255, 0, 127)) + bytes(29)
        weights = scalar_lanes(sources["Q8_0"],raw,grids)
        sw, sa = (half(32768),half(512)) if k in (0,11) else (half(1),half(1))
        terms.append(f32(f32(sa*sw)*dot(weights,a)))
    assert len(terms) == 160 and [(i,x) for i,x in enumerate(terms) if x] == [(0,2**24),(10,1),(11,-2**24)]
    assert fold32(terms[10:20]) == -16777215 and fold32(terms[:40]) == 0
    parts = [matrix["Q8_0","GEMV",arch].params[-1] for arch in ARCHES]
    assert parts == [16,16,4]
    assert [word(partition_fold(terms,p)) for p in parts] == [0x3f800000,0x3f800000,0x00000000]
    # Batch gather and inverse scatter retain each row's tree and epilogue.
    rows = [terms, terms[::-1], [1.0]*160]
    for p in parts:
        serial = [word(f32(half(0.5)*partition_fold(row,p)+1)) for row in rows]
        dest = [None]*3
        for i in (2,0,1):
            dest[i] = word(f32(half(0.5)*partition_fold(rows[i],p)+1))
        assert dest == serial

    q4 = bytes([0x88,0x89]+[0x88]*14)
    w = scalar_lanes(sources["Q4_0"], q4, grids)
    assert w == (0,1) + (0,)*30
    activations = struct.unpack("<32e", struct.pack("<32H", 0x57f0, 0x3400, *([0]*30)))
    assert activations == (127,F(1,4)) + (0,)*30
    scale = half(f32(max(map(abs,activations))*f32(F(1,127))))
    q8 = tuple(max(-127, min(127,round(f32(v*f32(1/scale))))) for v in activations)
    assert scale == 1 and q8 == (127,) + (0,)*31
    published = word(f32(f32(scale*half(1))*dot(w,q8)))
    dequant = word(fold32(f32(x*y) for x,y in zip(w,activations,strict=True)))
    assert (published,dequant) == (0x00000000,0x3e800000)
    print("  Q8_0 reduction at blocks 0, 10, 11 gives ROCm 0x3f800000 and CUDA 0x00000000.")
    print("  Q4_0 with half activation 1/4 gives published Q8 0x00000000 and Marlin-style FP16 dequant 0x3e800000.")


def dispatch_witnesses(matrix):
    # Captured grouped verifier records are a different workload from dense M512.
    grouped = {(19,12288,5120,15):("TensorCoreMma16",16), (19,12288,5120,16):("Dp4aRows",8)}
    pair = [grouped[19,N,K,m] for m in (15,16)]
    assert pair == [("TensorCoreMma16",16), ("Dp4aRows",8)]
    uses_matrix = [kind == "TensorCoreMma16" for kind,_ in pair]
    assert uses_matrix[0] and not uses_matrix[1]
    observations = {"gfx906":{64:16,448:16}, "gfx1100":{64:16,448:32}}
    possible = [threshold for threshold in range(1,514)
                if all((16 if m < threshold else 32) == mt
                       for m,mt in observations["gfx1100"].items())]
    assert possible == list(range(65,449))
    assert tuple(observations["gfx906"].values()) == (16,16)
    chosen = [matrix["IQ4_NL","GEMM",arch] for arch in ARCHES]
    assert [v.physical for v in chosen] == [4]*3
    assert [(v.kernel,v.params) for v in chosen] == [
        ("Cooperative",(128,32,2,4)), ("WMMA_iu8",(64,64,128)),
        ("MMA_s8",(64,4,(128,128,4,2),ASYNC))]
    print("  Captured grouped Q8 selects TensorCoreMma16 at M15 and Dp4aRows at M16.")
    print("  IQ4_NL dense uses cooperative NT128/MT32, wave64 NT128/MT64 WMMA and async IMMA tile 4.")


# Normalized setup/issue examples for the strict affine crossover. The XTX
# slopes and all setup components are illustrative. The CUDA core slope
# uses its reported MMA/DP4A throughput ratio. MI50 offers only v_dot4.
CUDA_ACCEL = F("327.6")/F("77.5")
MATRIX_COST = {
    # Five setup components (staging, fragments, half dots, tail, epilogue) and per-row slope.
    "gfx1100": ((24,16,4,0,4), F(2)),
    "sm_86": ((16,8,4,0,4), 8/CUDA_ACCEL),
}


def crossover_checks():
    for arch, (setup, slope) in MATRIX_COST.items():
        intercept = sum(setup)
        root = intercept/(8-slope)
        first = max(1,math.floor(root)+1)
        wins = [m for m in range(1,513) if intercept + m*slope < 8*m]
        assert wins == list(range(first,513))
        assert first == {"gfx1100":9, "sm_86":6}[arch]
        if arch == "gfx1100":
            assert root == 8 and intercept + 8*slope == 8*8
        for j,k in product(range(16),range(8)):
            m = j+16*k
            assert (k > (root-j)/16) == (intercept+slope*m < 8*m)
    # Affine memory/compute ridges include falling and equal slopes.
    for a,b,c,d in product(range(3),repeat=4):
        for m in range(1,9):
            crossed = a+b*m <= c+d*m
            if b < d:
                assert crossed == (m >= max(1, math.ceil(F(a-c,d-b))))
            elif b == d:
                assert crossed == (a <= c)
            else:
                assert crossed == (m <= F(c-a,b-d))

    # Compare cores on equal u and w, normalized to MI50's raw dot throughput.
    # Changing the effective unpack rate would change this cross-board ordering.
    relative = [F(rate,RATES[0][0]) for rate,_ in RATES]
    def share(u,w,r):
        return F(u)/(u + F(w)/r)
    for u,w in product((1,8,64), (8,64,512)):
        mi,xtx,rtx = (share(u,w,r) for r in relative)
        assert mi < xtx < rtx
        for r in (*relative, CUDA_ACCEL, 16):
            assert (share(u,w,r) > F(1,2)) == (u*r > w)
    assert round(100*CUDA_ACCEL) == 423 and share(1,64*8,16) == F(1,33)

    for tile,unpack,overhead in product((16,32,64), (1,3), (0,3,7)):
        first = tile*(overhead//unpack+1)+1
        wins = [m for m in range(1,601) if unpack+overhead < ((m+tile-1)//tile)*unpack]
        assert wins == list(range(first,601))
    # Distinct tile periods may cause an isolated win before all larger M win.
    def advantage(m):
        return ((m+3)//4)*5 - ((m+5)//6)*7 + F(m,8)-1
    period = math.lcm(4,6)
    step = 5*(period//4)-7*(period//6)+F(period,8)
    assert step > 0
    for j,k in product(range(1,period+1),range(9)):
        assert advantage(j+k*period) == advantage(j)+k*step
    first_by_residue = [j+period*max(0,math.floor(-advantage(j)/step)+1) for j in range(1,period+1)]
    first, permanent = min(first_by_residue), max(first_by_residue)-period+1
    sampled = [advantage(m)>0 for m in range(1,permanent+2*period)]
    assert first == sampled.index(True)+1 < permanent == max(i+2 for i,x in enumerate(sampled) if not x)
    print("  Normalized strict crossover fixtures give WMMA over v_dot4 first at M9 and MMA over dp4a at M6.")
    print("  At equal serial unpack cost and core work, unpack share rises MI50, XTX, 3090. MT64 at 16x gives 1/33.")


def finite_plan_checks(sources, matrix):
    """Minimize an explicit finite model for every cell, including the rejected one.

    Each plan consumes the same signed halves and retains the case-owned FP
    tree. The modeled units below price one K32 across rows. A scalar reference
    is always feasible. Slab setup costs 32 units per block of decoded weights.
    The register matrix candidates use complete 16-row fragments.
    """
    winners, iq4_minimizers = {}, []
    for (name, regime, arch), incumbent in matrix.items():
        src = sources[name]
        m = 1 if regime == "GEMV" else 512
        u = (1,4,8,5,16)[src.strategy]  # Representative unpack work per row tile.
        # Stable integer IDs order equal costs. The reference computes 32 MACs per row.
        candidates = [(32*m+u, 0, "reference")]
        engines = [("dp4a" if arch == "sm_86" else "v_dot4", 0, F(8), 1, 1)]
        if arch in MATRIX_COST and m%16 == 0:
            setup, slope = MATRIX_COST[arch]
            engine = "MMA_s8" if arch == "sm_86" else "WMMA_iu8"
            engines.append((engine, sum(setup), slope, 16, 3))
        for engine, setup, slope, mt, stable in engines:
            repeated = ((m+mt-1)//mt)*u
            candidates.extend(((setup+m*slope+repeated, stable, engine),
                               (setup+m*slope+u+32, stable+1, engine+" slab")))
        best = min(candidates, key=lambda p:p[:2])
        assert all(best[:2] <= other[:2] for other in candidates)
        assert min(reversed(candidates), key=lambda p:p[:2]) == best
        if name == "IQ4_NL" and regime == "GEMM":
            iq4_minimizers.append({p[2] for p in candidates if p[0] == best[0]})
        winners[name,regime,arch] = best
        if isinstance(incumbent,Rejection):
            assert name == "Q2_0" and best[2] == "MMA_s8 slab"
            assert isinstance(cuda_dense(src.physical,3,REGISTER), Leaf)
    assert len(winners) == 138
    assert iq4_minimizers == [{"v_dot4 slab"}, {"WMMA_iu8 slab"}, {"MMA_s8 slab"}]
    assert not set.intersection(*iq4_minimizers)
    for name, regime, arch in product(sources,REGIMES,ARCHES):
        engine = winners[name,regime,arch][2]
        if regime == "GEMV":
            assert engine == ("dp4a" if arch == "sm_86" else "v_dot4")
        elif arch == "gfx906":
            assert engine == "v_dot4 slab"
        else:
            matrix_engine = "WMMA_iu8" if arch == "gfx1100" else "MMA_s8"
            assert engine == matrix_engine + ("" if sources[name].strategy == 0 else " slab")
    print("  All 138 cells have a finite-model minimum under the declared costs and full-fragment constraints.")


def residency_checks():
    mib = 2**20
    per_col = math.ceil(F(2560,32))*34
    capacities = (4*mib,6*mib,96*mib)  # MI50 L2, 3090 L2, XTX Infinity Cache.
    widths = tuple(c//per_col for c in capacities)
    assert widths == (1542,2313,37008) and widths[2] == 24*widths[0]
    for cap in capacities:
        for n,q,reserve in product((2560,12288,65536), (1,16,128), (0,128*1024)):
            tiles = min(n//q,(cap-reserve)//(q*per_col))
            assert tiles*q <= n and reserve+tiles*q*per_col <= cap
            assert (tiles+1)*q > n or reserve+(tiles+1)*q*per_col > cap
            tail = min(n-tiles*q,(cap-reserve)//per_col-tiles*q)
            assert 0 <= tail < q and reserve+(tiles*q+tail)*per_col <= cap
    layer = 2560*per_col
    assert layer == 6963200 and F(layer,mib) == F("6.640625") and capacities[-1]//layer == 14
    assert layer+10*3*320*per_col == 33075200 <= capacities[-1]

    # Full-line stores and a one-set trace. Count a dirty victim on replacement
    # or ordinary retirement even if every live slab read hits.
    def traffic(events, ways, discard):
        live = {}
        misses = writes = 0
        for kind, line in events:
            if kind == "retire":
                writes += live.pop(line,False) and not discard
                continue
            if line not in live:
                misses += kind == "read"
                if len(live) == ways:
                    writes += live.pop(next(iter(live)))  # FIFO victim.
                live[line] = False
            if kind == "store":
                live[line] = True
        return misses, writes
    trace = (("store",0),("read",0),("retire",0))
    assert traffic(trace,1,False) == (0,1) and traffic(trace,1,True) == (0,0)
    conflict = (("store",0),("store",1),("read",0))
    assert traffic(conflict,1,False) == (1,2) and traffic(conflict,2,False) == (0,0)
    print("  K2560 at 34 B/K32 fits 1,542 MI50 L2, 2,313 RTX L2 and 37,008 XTX Infinity Cache columns (24x MI50).")


def resource_checks():
    vec = F("5878.4")*F("0.28")
    bw = F("876.8")
    q8, q4, iq2 = (F(x)/bw for x in (34,18,F("10.25")))
    assert vec == F("1645.952")
    assert 12/vec < q8 and 36/vec > q4
    assert (28+14)/vec < F("26.25")/bw  # Q6 two-resource comparison.
    assert max(q8, 12/vec) == max(q8, 11/vec) == q8
    assert iq2 < q8 < 66/vec <= (66+14)/vec
    assert max(iq2,80/vec) > max(q8,12/vec)
    for b,u,c,l,t in product(range(4),repeat=5):
        if max(u+c,l,t) <= b:
            for faster in range(u+1):
                assert max(b,faster+c,l,t) == max(b,u+c,l,t) == b
    for small,big,x,y in product(range(4), repeat=4):
        if small < big:
            assert (max(small,x) > max(big,y)) == (x > max(big,y))
    # Equal bandwidth and matrix ceilings allow opposite phase bottlenecks.
    demands = [(2,0,1+unpack,1,0) for unpack in (0,1,3)]
    peaks = [{i for i,value in enumerate(d) if value == max(d)} for d in demands]
    assert peaks == [{0},{0,2},{2}]
    assert sum(map(max, demands)) == 8
    assert round(1000*F("36.13")/F("35.32")) == 1023
    assert round(1000*F("16.28")/F("13.11")) == 1242
    assert 8785920 < 10076160 and F("153.555") > F("145.717")
    print("  The MI50 M1 model hides Q8 unpack. Q4_K crosses the vector roof and IQ2_S can lose to larger Q8_0.")


def interval_checks(matrix):
    # Enumerate positive quarter-unit times in independent closed intervals.
    # Include separated, overlapping, touching and point intervals.
    endpoints = [F(i,4) for i in range(1,9)]
    intervals = [(l,u) for l in endpoints for u in endpoints if l <= u]
    for (l0,u0),(l1,u1) in product(intervals, repeat=2):
        ratios = [a/b for a in endpoints if l0 <= a <= u0
                  for b in endpoints if l1 <= b <= u1]
        low, high = l0/u1, u0/l1
        assert (min(ratios),max(ratios)) == (low,high)
        assert all(r > 1 for r in ratios) == (l0 > u1)
    def speedup(cell, baseline, candidate):
        return None if isinstance(cell,Rejection) else baseline/candidate
    for cell in matrix.values():
        result = speedup(cell,F(5),F(4))
        if isinstance(cell,Rejection):
            assert result is None
        else:
            assert result == F(5,4)
    print("  Independent time intervals attain both speedup bounds L0/U1 and U0/L1. Strict gain requires L0 > U1.")


def main():
    if not __debug__:
        raise SystemExit("Verification requires enabled assertions.")
    print("QFN verification | pinned decode words, dispatch leaves and exact cost models")
    print("\nTrack 36. Large-grid IQ decoding")
    grids = load_grids()
    sign_checks()
    grid_rom_checks(grids)
    dyadic_subtotals()
    packet_checks(grids)
    information_witnesses(grids)
    grid_cost_checks()
    print("\nTrack 37. Cross-architecture dispatch")
    sources, matrix = dispatch_checks()
    synthesis_checks(sources,grids)
    engine_checks()
    numerical_witnesses(sources,matrix,grids)
    dispatch_witnesses(matrix)
    crossover_checks()
    finite_plan_checks(sources,matrix)
    residency_checks()
    resource_checks()
    interval_checks(matrix)
    print("\nPASS  Both tracks verified.")


if __name__ == "__main__":
    main()
