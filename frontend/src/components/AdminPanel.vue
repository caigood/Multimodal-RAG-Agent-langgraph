<template>
  <div class="admin-panel">
    <!-- 知识库详情视图 -->
    <div v-if="currentCollection">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px">
        <el-button :icon="ArrowLeft" circle size="small" @click="currentCollection = null" />
        <span style="font-size:16px;font-weight:600">{{ currentCollection.display_name || currentCollection.name }}</span>
        <el-tag type="info" size="small">{{ currentCollection.name }}</el-tag>
        <el-tag size="small">{{ detailModel || '—' }}</el-tag>
      </div>
      <el-tabs v-model="detailTab" type="border-card">
        <el-tab-pane label="📤 上传文档" name="upload">
          <DocUpload
            :collection="currentCollection.name"
            :image-mode="currentCollection.image_mode"
            @go-categories="$emit('go-categories')"
          />
        </el-tab-pane>
        <el-tab-pane label="📚 文件列表" name="files">
          <DocList ref="docListRef" :collection="currentCollection.name" @view-chunks="openChunkEditor" />
        </el-tab-pane>
        <el-tab-pane label="🔍 切片检索" name="search">
          <DocSearch :collection="currentCollection.name" :retrieval-config="currentCollection.retrieval_config" />
        </el-tab-pane>
      </el-tabs>

      <el-dialog
        v-model="chunkEditorVisible"
        :title="`🧩 切片编辑 — ${currentJobId}`"
        width="92%" top="4vh" destroy-on-close
      >
        <ChunkEditorPanel :job-id="currentJobId" :readonly="chunkEditorReadonly" :image-mode="currentCollection?.image_mode || false" @vectorized="onVectorized" />
      </el-dialog>
    </div>

    <!-- 知识库列表/创建/配置 -->
    <el-tabs v-else v-model="currentTab" class="admin-tabs">

      <!-- 知识库列表 -->
      <el-tab-pane label="📚 知识库列表" name="collections">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <div>
                <span>知识库列表</span>
              </div>
              <el-button type="primary" size="small" @click="loadCollections" :loading="colListLoading">刷新</el-button>
            </div>
          </template>
          <el-table :data="collections" v-loading="colListLoading" empty-text="暂无知识库">
            <el-table-column prop="name" label="知识库名称" min-width="160" />
            <el-table-column label="Embedding 模型" min-width="160">
              <template #default="{ row }">{{ rowModel(row) || '—' }}</template>
            </el-table-column>
            <el-table-column prop="vector_dim" label="维度" width="80" />
            <el-table-column prop="full_text_retrieval_fields" label="全文检索字段" min-width="120" show-overflow-tooltip />
            <el-table-column label="图文模式" width="90" align="center">
              <template #default="{ row }">
                <el-tag v-if="row.image_mode" type="warning" size="small">图文</el-tag>
                <el-tag v-else type="info" size="small">普通</el-tag>
              </template>
            </el-table-column>
            <el-table-column label="元数据字段" min-width="200" show-overflow-tooltip>
              <template #default="{ row }">
                <span>{{ formatMetaFields(row.metadata_fields) }}</span>
              </template>
            </el-table-column>
            <el-table-column label="操作" width="240" fixed="right">
              <template #default="{ row }">
                <div style="display:flex;align-items:center;white-space:nowrap">
                  <el-button type="primary" size="small" plain @click="enterCollection(row)">管理</el-button>
                  <el-button type="warning" size="small" plain style="margin-left:4px" @click="openRetrievalDialog(row)">配置</el-button>
                  <el-popconfirm
                    :title="`确认删除知识库「${row.name}」？`"
                    confirm-button-text="删除" cancel-button-text="取消"
                    confirm-button-type="danger"
                    @confirm="deleteCollection(row.name)"
                  >
                    <template #reference>
                      <el-button type="danger" size="small" plain style="margin-left:4px">删除</el-button>
                    </template>
                  </el-popconfirm>
                </div>
              </template>
            </el-table-column>
          </el-table>
        </el-card>

        <!-- 检索配置 dialog -->
        <el-dialog v-model="retrievalDialogVisible" :title="`检索配置 — ${retrievalTarget?.name}`" width="520px" destroy-on-close>
          <el-form :model="retrievalForm" label-width="160px">

            <el-divider content-position="left">混合检索</el-divider>
            <el-divider content-position="left">检索数量</el-divider>
            <el-form-item label="多文档：文档数">
              <el-input-number v-model="retrievalForm.multi_doc_top_k" :min="1" :max="500" style="width:120px" />
              <div class="tip">{{ retrievalForm.rerank_enabled ? '作为 Rerank 候选池，建议 ≥ 50' : '最多返回多少个不同文档的结果' }}</div>
            </el-form-item>
            <el-form-item label="多文档：每文档 Chunk">
              <el-input-number v-model="retrievalForm.multi_doc_group_size" :min="1" :max="20" style="width:120px" />
              <div class="tip">每个文档最多取几个最相关 chunk</div>
            </el-form-item>
            <el-form-item label="单文档：Chunk 数">
              <el-input-number v-model="retrievalForm.single_doc_top_k" :min="1" :max="500" style="width:120px" />
              <div class="tip">{{ retrievalForm.rerank_enabled ? '作为 Rerank 候选池，建议 ≥ 30' : '检索返回的 chunk 数量' }}</div>
            </el-form-item>
            <el-form-item label="严格 Chunk 数">
              <el-switch v-model="retrievalForm.strict_group_size" active-text="开启" inactive-text="关闭" />
              <div class="tip">强制凑满每文档 chunk 数，通常无需开启</div>
            </el-form-item>

            <el-divider content-position="left">生成</el-divider>
            <el-form-item label="启用 Rerank">
              <el-switch v-model="retrievalForm.rerank_enabled" active-text="开启" inactive-text="关闭" />
              <div class="tip">用系统配置的 Rerank 模型重排候选切片，提升精度，增加约 1-2s 延迟</div>
            </el-form-item>
            <el-form-item v-if="!retrievalForm.rerank_enabled" label="送给 LLM 的切片数">
              <el-input-number v-model="retrievalForm.llm_context_top_k" :min="1" :max="50" style="width:120px" />
              <div class="tip">按检索分数取 top-N 送入 LLM，默认 10</div>
            </el-form-item>
            <template v-if="retrievalForm.rerank_enabled">
              <el-form-item label="单文档 Top-K">
                <el-input-number v-model="retrievalForm.single_doc_rerank_top_k" :min="1" :max="50" style="width:120px" />
                <div class="tip">Rerank 后送入 LLM 的切片数</div>
              </el-form-item>
              <el-form-item label="多文档 Top-K">
                <el-input-number v-model="retrievalForm.multi_doc_rerank_top_k" :min="1" :max="50" style="width:120px" />
                <div class="tip">Rerank 后送入 LLM 的切片数</div>
              </el-form-item>
            </template>
            <el-form-item label="对话记忆轮数">
              <el-input-number v-model="retrievalForm.memory_turns" :min="1" :max="10" style="width:120px" />
              <div class="tip">保留最近 N 轮历史用于查询改写，默认 2</div>
            </el-form-item>

          </el-form>
          <template #footer>
            <el-button @click="retrievalDialogVisible = false">取消</el-button>
            <el-button type="primary" @click="saveRetrievalConfig" :loading="retrievalSaving">保存</el-button>
          </template>
        </el-dialog>
      </el-tab-pane>

      <!-- 创建知识库 -->
      <el-tab-pane label="➕ 创建知识库" name="create">
        <el-card shadow="hover">
          <template #header><span>创建知识库</span></template>
          <el-form :model="colForm" label-width="160px" style="max-width:780px">

            <el-divider content-position="left">基础配置</el-divider>
            <el-form-item label="知识库名称" required>
              <el-input v-model="colForm.collection" placeholder="例如: my_knowledge" style="width:260px" />
              <div class="tip">小写字母、数字、下划线</div>
            </el-form-item>

            <el-divider content-position="left">元数据字段</el-divider>
            <el-form-item label="可选字段">
              <div class="preset-fields">
                <div v-for="preset in PRESET_FIELDS" :key="preset.key" class="preset-row">
                  <el-checkbox
                    v-model="preset.enabled"
                    style="width:160px;font-weight:500"
                  >{{ preset.label }}（{{ preset.key }}）</el-checkbox>
                  <template v-if="preset.enabled">
                    <el-checkbox v-model="preset.fulltext" :disabled="!isTextType(preset.type)" style="margin-left:16px">全文检索</el-checkbox>
                    <el-checkbox v-model="preset.index" style="margin-left:8px">标量索引</el-checkbox>
                    <el-tag v-if="preset.auto_inject" type="success" size="small" style="margin-left:12px">
                      {{ autoInjectLabel(preset.auto_inject) }}
                    </el-tag>
                  </template>
                  <span v-else class="tip" style="margin-left:16px">{{ preset.description }}</span>
                </div>
              </div>
            </el-form-item>

            <el-divider content-position="left">向量配置</el-divider>
            <el-form-item label="Embedding 模型">
              <el-tag type="success">{{ envModel || '加载中…' }}</el-tag>
              <div class="tip">标准库使用 EMBEDDING_MODEL，多模态库使用 MULTIMODAL_EMBEDDING_MODEL</div>
            </el-form-item>
            <el-form-item label="向量维度" required>
              <el-select v-model="colForm.dimension" style="width:200px" placeholder="请选择向量维度">
                <el-option v-for="d in availableDims" :key="d" :label="`${d} 维`" :value="d" />
              </el-select>
              <span class="tip" style="margin-left:8px">{{ dimTip }}</span>
            </el-form-item>

            <el-divider content-position="left">图文模式</el-divider>
            <el-form-item label="知识库类型">
              <el-radio-group v-model="colForm.kb_type" @change="onKbTypeChange">
                <el-radio value="standard">标准（文本检索）</el-radio>
                <el-radio value="multimodal">多模态（文本 + 图片联合检索）</el-radio>
              </el-radio-group>
              <div class="tip">标准库和多模态库统一使用后端 .env 的 EMBEDDING_MODEL；多模态库的文字和图片在同一语义空间</div>
            </el-form-item>
            <el-form-item label="启用图文模式">
              <el-switch v-model="colForm.image_mode" :disabled="colForm.kb_type === 'multimodal'" active-text="开启" inactive-text="关闭" />
              <div class="tip">标准库也可开启图文解析；多模态库必须开启，以保证图片可参与联合检索</div>
            </el-form-item>

            <el-divider content-position="left">检索配置</el-divider>
            <el-form-item label="多文档：文档数">
              <el-input-number v-model="colForm.retrieval_config.multi_doc_top_k" :min="1" :max="500" style="width:120px" />
              <div class="tip">{{ colForm.retrieval_config.rerank_enabled ? '作为 Rerank 候选池，建议 ≥ 50' : '最多返回多少个不同文档的结果' }}</div>
            </el-form-item>
            <el-form-item label="多文档：每文档 Chunk">
              <el-input-number v-model="colForm.retrieval_config.multi_doc_group_size" :min="1" :max="20" style="width:120px" />
            </el-form-item>
            <el-form-item label="单文档：Chunk 数">
              <el-input-number v-model="colForm.retrieval_config.single_doc_top_k" :min="1" :max="500" style="width:120px" />
              <div class="tip">{{ colForm.retrieval_config.rerank_enabled ? '作为 Rerank 候选池，建议 ≥ 30' : '检索返回的 chunk 数量' }}</div>
            </el-form-item>
            <el-divider content-position="left">生成</el-divider>
            <el-form-item label="启用 Rerank">
              <el-switch v-model="colForm.retrieval_config.rerank_enabled" active-text="开启" inactive-text="关闭" />
              <div class="tip">用系统配置的 Rerank 模型重排候选切片，提升精度，增加约 1-2s 延迟</div>
            </el-form-item>
            <el-form-item v-if="!colForm.retrieval_config.rerank_enabled" label="送给 LLM 的切片数">
              <el-input-number v-model="colForm.retrieval_config.llm_context_top_k" :min="1" :max="50" style="width:120px" />
              <div class="tip">按检索分数取 top-N 送入 LLM，默认 10</div>
            </el-form-item>
            <template v-if="colForm.retrieval_config.rerank_enabled">
              <el-form-item label="单文档 Top-K">
                <el-input-number v-model="colForm.retrieval_config.single_doc_rerank_top_k" :min="1" :max="50" style="width:120px" />
                <div class="tip">Rerank 后送入 LLM 的切片数</div>
              </el-form-item>
              <el-form-item label="多文档 Top-K">
                <el-input-number v-model="colForm.retrieval_config.multi_doc_rerank_top_k" :min="1" :max="50" style="width:120px" />
                <div class="tip">Rerank 后送入 LLM 的切片数</div>
              </el-form-item>
            </template>

            <el-form-item>
              <el-button type="primary" @click="createCollection" :loading="colCreateLoading">创建知识库</el-button>
              <el-button @click="resetColForm">重置</el-button>
            </el-form-item>
          </el-form>
        </el-card>
      </el-tab-pane>

      <!-- 配置信息 -->
      <el-tab-pane label="📊 配置信息" name="config">
        <el-card shadow="hover">
          <template #header>
            <div class="card-header">
              <span>当前 ADB 配置</span>
              <el-button type="primary" size="small" @click="loadConfig" :loading="configLoading">刷新</el-button>
            </div>
          </template>
          <el-descriptions :column="2" border v-if="config">
            <el-descriptions-item label="Milvus 地址" :span="2">
              {{ config.milvus?.host }}:{{ config.milvus?.port }}
            </el-descriptions-item>
            <el-descriptions-item label="PostgreSQL" :span="2">
              {{ config.postgres?.host }}:{{ config.postgres?.port }} / {{ config.postgres?.db }}
            </el-descriptions-item>
            <el-descriptions-item label="文本 Embedding 模型">{{ config.embedding?.text?.model || '—' }}</el-descriptions-item>
            <el-descriptions-item label="多模态 Embedding 模型">{{ config.embedding?.multimodal?.model || '—' }}</el-descriptions-item>
            <el-descriptions-item label="文本可选维度" :span="2">
              {{ (config.embedding?.text?.supported_dimensions || []).join(' / ') }}
            </el-descriptions-item>
            <el-descriptions-item label="多模态可选维度" :span="2">
              {{ (config.embedding?.multimodal?.supported_dimensions || []).join(' / ') }}
            </el-descriptions-item>
          </el-descriptions>
          <el-empty v-else description="暂无配置信息" />
        </el-card>
      </el-tab-pane>

    </el-tabs>
  </div>
</template>

<script setup>
import { ref, reactive, watch, onMounted, computed } from 'vue'
import { ElMessage } from 'element-plus'
import { ArrowLeft } from '@element-plus/icons-vue'
import { docApi } from '../services/docApi'
import DocUpload from './doc/DocUpload.vue'
import DocList from './doc/DocList.vue'
import DocSearch from './doc/DocSearch.vue'
import ChunkEditorPanel from './doc/ChunkEditorPanel.vue'

const props = defineProps({
  activeTab: { type: String, default: 'collections' },
  resetKey: { type: Number, default: 0 }
})

const currentTab = ref(props.activeTab)
watch(() => props.activeTab, (v) => { currentTab.value = v })

// ── 预定义字段（后续在此扩展）────────────────────────────────────────────────
const PRESET_FIELDS = reactive([
  {
    key: 'title',
    label: '标题',
    type: 'text',
    enabled: false,
    fulltext: true,
    index: false,
    auto_inject: 'filename_prefix',
    description: '自动从文件名提取（去掉扩展名）',
  },
  // 后续扩展示例：
  // { key: 'category', label: '类目', type: 'text', enabled: false, fulltext: false, index: true, auto_inject: 'category_name', description: '自动注入类目名' },
  // { key: 'questions', label: '预设问题', type: 'text', enabled: false, fulltext: true, index: false, auto_inject: 'preset_questions', description: '预设问题列表' },
])

const autoInjectLabel = (v) => {
  const map = { filename_prefix: '自动注入文件名', category_name: '自动注入类目名', preset_questions: '预设问题' }
  return map[v] || v
}
const isTextType = (t) => ['text', 'jsonb'].includes(t)
const formatMetaFields = (fields) => {
  if (!fields || !fields.length) return '-'
  return fields.map(f => f.key).join(', ')
}

// ── 知识库详情 ────────────────────────────────────────────────────────────────
const currentCollection = ref(null)
// 知识库详情页当前标签；每次进入知识库都回到“上传文档”
const detailTab = ref('upload')
const chunkEditorVisible = ref(false)
const currentJobId = ref('')
const chunkEditorReadonly = ref(false)
const docListRef = ref(null)

// 每次从左侧重新进入知识库，都回到列表首页，不保留详情页状态。
watch(() => props.resetKey, () => {
  currentTab.value = 'collections'
  currentCollection.value = null
  chunkEditorVisible.value = false
  currentJobId.value = ''
})

const enterCollection = (row) => {
  detailTab.value = 'upload'
  currentCollection.value = row
}
const openChunkEditor = (jobId, readonly = false) => {
  currentJobId.value = jobId
  chunkEditorReadonly.value = readonly
  chunkEditorVisible.value = true
}
const onVectorized = () => { docListRef.value?.load() }

// ── 配置信息 ──────────────────────────────────────────────────────────────────
const config = ref(null)
const configLoading = ref(false)
const loadConfig = async () => {
  configLoading.value = true
  try {
    const { data } = await docApi.getAdminConfig()
    if (data.success) {
      config.value = data.data
      applyEmbeddingDefaults()
    }
  } catch (e) {
    ElMessage.error('加载配置失败: ' + (e.response?.data?.detail || e.message))
  } finally { configLoading.value = false }
}

// ── 知识库列表 ────────────────────────────────────────────────────────────────
const collections = ref([])
const colListLoading = ref(false)

const loadCollections = async () => {
  colListLoading.value = true
  try {
    const { data } = await docApi.listCollections()
    if (data.success) collections.value = data.data.collections || []
  } catch (e) {
    ElMessage.error('查询失败: ' + (e.response?.data?.detail || e.message))
  } finally { colListLoading.value = false }
}

const deleteCollection = async (collectionName) => {
  try {
    await docApi.deleteCollection(collectionName)
    ElMessage.success(`知识库「${collectionName}」已删除`)
    await loadCollections()
  } catch (e) {
    ElMessage.error('删除失败: ' + (e.response?.data?.detail || e.message))
  }
}

// ── 创建知识库 ────────────────────────────────────────────────────────────────
const colCreateLoading = ref(false)

const defaultColForm = () => ({
  collection: '',
  embedding_model: '',
  dimension: null,
  image_mode: false,
  kb_type: 'standard',
  retrieval_config: {
    multi_doc_top_k: 20,
    multi_doc_group_size: 3,
    strict_group_size: false,
    single_doc_top_k: 20,
    llm_context_top_k: 10,
    image_vector_dim: 1536,
    memory_turns: 2,
    rerank_enabled: false,
    single_doc_rerank_top_k: 5,
    multi_doc_rerank_top_k: 10,
  },
})
const colForm = ref(defaultColForm())

// 向量模型由后端 .env 按知识库类型指定；前端只展示并让用户选择对应模型支持的维度
const textModel = computed(() => config.value?.embedding?.text?.model || '')
const multimodalModel = computed(() => config.value?.embedding?.multimodal?.model || '')
const modelForType = (kbType) => (kbType === 'multimodal' ? multimodalModel.value : textModel.value)
const rowModel = (row) => row?.embedding_model || modelForType(row?.kb_type) || ''
const detailModel = computed(() => (currentCollection.value ? rowModel(currentCollection.value) : ''))

// 当前创建表单类型对应的 env 模型
const envModel = computed(() => modelForType(colForm.value.kb_type))
const availableDims = computed(() => {
  const embedding = config.value?.embedding
  const conf = colForm.value.kb_type === 'multimodal' ? embedding?.multimodal : embedding?.text
  const dims = conf?.supported_dimensions
  return (dims && dims.length) ? dims : [1024]
})
const dimTip = computed(() => `可选维度：${availableDims.value.join(' / ')}`)

const applyEmbeddingDefaults = () => {
  colForm.value.embedding_model = envModel.value
  // 默认 1536；如果当前模型不支持，则退回第一个可用维度
  colForm.value.dimension = availableDims.value.includes(1536)
    ? 1536
    : availableDims.value[0]
  colForm.value.retrieval_config.image_vector_dim = colForm.value.dimension
}

const onKbTypeChange = (value) => {
  if (value === 'multimodal') colForm.value.image_mode = true
  applyEmbeddingDefaults()
}

const createCollection = async () => {
  if (!colForm.value.collection) return ElMessage.warning('请填写知识库名称')
  if (colForm.value.dimension == null || colForm.value.dimension <= 0) {
    return ElMessage.warning('请选择有效的向量维度')
  }
  if (!availableDims.value.includes(colForm.value.dimension)) {
    return ElMessage.warning('当前向量模型不支持该维度')
  }
  if (!envModel.value) {
    return ElMessage.warning('未读取到后端向量模型配置，请刷新配置信息后重试')
  }
  if (colForm.value.kb_type === 'multimodal') colForm.value.image_mode = true
  colCreateLoading.value = true
  try {
    const enabledFields = PRESET_FIELDS
      .filter(f => f.enabled)
      .map(f => ({
        key: f.key,
        type: f.type,
        fulltext: f.fulltext,
        index: f.index,
        auto_inject: f.auto_inject || null,
      }))

    // 标准库和多模态库统一使用 env 模型；多模态的 image_dense 与 dense 共用同一维度
    const vectorDim = colForm.value.dimension
    const payload = {
      name: colForm.value.collection,
      display_name: colForm.value.collection,
      image_mode: colForm.value.image_mode,
      kb_type: colForm.value.kb_type,
      embedding_model: envModel.value,
      vector_dim: vectorDim,
      metadata_fields: enabledFields,
      retrieval_config: {
        ...colForm.value.retrieval_config,
        image_vector_dim: vectorDim,
      },
    }
    const { data } = await docApi.createCollection(payload)
    if (data.success) {
      ElMessage.success(`知识库「${colForm.value.collection}」创建成功`)
      resetColForm()
      currentTab.value = 'collections'
      await loadCollections()
    }
  } catch (e) {
    ElMessage.error('创建失败: ' + (e.response?.data?.detail || e.message))
  } finally { colCreateLoading.value = false }
}

const resetColForm = () => {
  colForm.value = defaultColForm()
  applyEmbeddingDefaults()
  PRESET_FIELDS.forEach(f => { f.enabled = false; f.fulltext = f.key === 'title'; f.index = false })
}

// ── 检索配置 dialog ───────────────────────────────────────────────────────────
const retrievalDialogVisible = ref(false)
const retrievalTarget = ref(null)
const retrievalSaving = ref(false)
const defaultRetrievalForm = () => ({
  multi_doc_top_k: 20, multi_doc_group_size: 3, strict_group_size: false,
  single_doc_top_k: 20, llm_context_top_k: 10, memory_turns: 2,
  rerank_enabled: false,
  single_doc_rerank_top_k: 5, multi_doc_rerank_top_k: 10,
})
const retrievalForm = ref(defaultRetrievalForm())

const openRetrievalDialog = (row) => {
  retrievalTarget.value = row
  const rc = row.retrieval_config || {}
  retrievalForm.value = {
    multi_doc_top_k:       rc.multi_doc_top_k       ?? 20,
    multi_doc_group_size:  rc.multi_doc_group_size  ?? 3,
    strict_group_size:     rc.strict_group_size     ?? false,
    single_doc_top_k:      rc.single_doc_top_k      ?? 20,
    llm_context_top_k:     rc.llm_context_top_k     ?? 10,
    memory_turns:          rc.memory_turns          ?? 2,
    rerank_enabled:        rc.rerank_enabled        ?? false,
    single_doc_rerank_top_k: rc.single_doc_rerank_top_k ?? 5,
    multi_doc_rerank_top_k:  rc.multi_doc_rerank_top_k  ?? 10,
  }
  retrievalDialogVisible.value = true
}

const saveRetrievalConfig = async () => {
  retrievalSaving.value = true
  try {
    const { data } = await docApi.updateCollection(retrievalTarget.value.name, {
      retrieval_config: retrievalForm.value,
    })
    if (data.success) {
      ElMessage.success('检索配置已保存')
      retrievalDialogVisible.value = false
      await loadCollections()
    }
  } catch (e) {
    ElMessage.error('保存失败: ' + (e.response?.data?.detail || e.message))
  } finally { retrievalSaving.value = false }
}

onMounted(async () => {
  await loadConfig()
  await loadCollections()
})
</script>

<style scoped>
.admin-panel { padding: 0; max-width: 1200px; margin: 0 auto; }
.admin-tabs { margin-top: 0; }
.preset-fields { display: flex; flex-direction: column; gap: 10px; }
.preset-row { display: flex; align-items: center; padding: 10px 14px; border-radius: 8px; }
:deep(.el-divider__text) { font-weight: 600; }
</style>
